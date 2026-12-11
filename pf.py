import os
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from concurrent.futures import ProcessPoolExecutor

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _sieve_chunk(args):
    low, high, base_primes = args
    is_prime = np.ones(high - low, dtype=bool)
    for p in base_primes:
        start = max(p * p, ((low + p - 1) // p) * p)
        if start < high:
            is_prime[start - low :: p] = False
    return np.nonzero(is_prime)[0] + low


def get_primes_parallel(limit, num_workers=None):
    sqrt_limit = int(limit**0.5)
    base_sieve = np.ones(sqrt_limit + 1, dtype=bool)
    base_sieve[:2] = False
    for i in range(2, int(sqrt_limit**0.5) + 1):
        if base_sieve[i]:
            base_sieve[i * i :: i] = False
    base_primes = np.nonzero(base_sieve)[0]

    num_workers = num_workers or os.cpu_count() or 4
    low_start = sqrt_limit + 1
    chunk_size = max(50_000, ((limit + 1 - low_start) + num_workers - 1) // num_workers)
    tasks = [(low, min(low + chunk_size, limit + 1), base_primes) for low in range(low_start, limit + 1, chunk_size)]

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(_sieve_chunk, tasks))
    return np.concatenate([base_primes] + results)


def _cpu_convolve_chunk(args):
    window_counts_slice, kernel_matrix = args
    return window_counts_slice @ kernel_matrix


def precompute_layers(angles, gaps, gap_groups, num_bins, window_size, step_size, sigma, bump_height):
    window_chunks = max(1, window_size // step_size)
    effective_window = window_chunks * step_size
    num_chunks = len(angles) // step_size
    trimmed_len = num_chunks * step_size

    bins = ((angles[:trimmed_len] / (2 * np.pi)) * num_bins).astype(np.int64) % num_bins
    bins_chunked = bins.reshape(num_chunks, step_size)
    gaps_chunked = gaps[:trimmed_len].reshape(num_chunks, step_size)

    bin_idx = np.arange(num_bins)
    diff = np.minimum(np.abs(bin_idx[:, None] - bin_idx[None, :]), num_bins - np.abs(bin_idx[:, None] - bin_idx[None, :]))
    kernel_matrix = (bump_height * np.exp(-0.5 * (diff / sigma) ** 2)).astype(np.float32)

    num_frames = num_chunks - window_chunks + 1
    all_layers = np.zeros((len(gap_groups), num_frames, num_bins), dtype=np.float32)

    device = None
    if HAS_TORCH:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")

    if device is not None:
        print(f"Computing {num_frames} frames on GPU ({device})...")
        kernel_t = torch.from_numpy(kernel_matrix).to(device)
        bins_t = torch.from_numpy(bins_chunked).to(device)
        ones_t = torch.ones_like(bins_t, dtype=torch.float32)

        for g_idx, (_, cond, _) in enumerate(gap_groups):
            mask_t = torch.from_numpy(cond(gaps_chunked)).to(device)
            chunk_hist = torch.zeros((num_chunks, num_bins), dtype=torch.float32, device=device)
            chunk_hist.scatter_add_(1, bins_t, ones_t * mask_t)
            csum = torch.vstack([torch.zeros((1, num_bins), device=device), torch.cumsum(chunk_hist, dim=0)])
            window_counts = csum[window_chunks:] - csum[:-window_chunks]
            all_layers[g_idx] = (window_counts @ kernel_t).cpu().numpy()
    else:
        workers = os.cpu_count() or 4
        print(f"Computing {num_frames} frames across {workers} CPU cores...")
        for g_idx, (_, cond, _) in enumerate(gap_groups):
            mask = cond(gaps_chunked)
            chunk_hist = np.zeros((num_chunks, num_bins), dtype=np.float32)
            rows = np.repeat(np.arange(num_chunks), step_size)[mask.ravel()]
            cols = bins_chunked.ravel()[mask.ravel()]
            np.add.at(chunk_hist, (rows, cols), 1.0)
            csum = np.vstack([np.zeros((1, num_bins), dtype=np.float32), np.cumsum(chunk_hist, axis=0)])
            window_counts = csum[window_chunks:] - csum[:-window_chunks]
            splits = np.array_split(window_counts, workers)
            with ProcessPoolExecutor(max_workers=workers) as executor:
                all_layers[g_idx] = np.vstack(list(executor.map(_cpu_convolve_chunk, [(s, kernel_matrix) for s in splits])))

    return all_layers, effective_window


if __name__ == "__main__":
    LIMIT = 5_000_000
    WINDOW_SIZE = 1000
    STEP_SIZE = 100
    NUM_BINS = 360
    SIGMA = 2.5
    BUMP_HEIGHT = 0.025
    BASE_RADIUS = 1.0

    t0 = time.perf_counter()
    primes = get_primes_parallel(LIMIT)
    print(f"Generated {len(primes)} primes up to {LIMIT} in {time.perf_counter() - t0:.2f}s")

    gaps = np.diff(primes)
    local_avg = np.log(primes[:-1])
    angles = ((gaps / local_avg) % 1.0) * 2 * np.pi

    gap_groups = [
        ("Gap = 2", lambda g: g == 2, "#ff4081"),
        ("Gap = 4", lambda g: g == 4, "#00e5ff"),
        ("Gap = 6", lambda g: g == 6, "#ffea00"),
        ("Gap = 8", lambda g: g == 8, "#76ff03"),
        ("Gap = 10", lambda g: g == 10, "#e040fb"),
        ("Gap >= 12", lambda g: g >= 12, "#ff9100"),
    ]

    layers, effective_window = precompute_layers(
        angles, gaps, gap_groups, NUM_BINS, WINDOW_SIZE, STEP_SIZE, SIGMA, BUMP_HEIGHT
    )
    stacked_r = BASE_RADIUS + np.cumsum(layers, axis=0)
    num_frames = stacked_r.shape[1]

    theta_grid = np.linspace(0, 2 * np.pi, NUM_BINS, endpoint=False)
    theta_closed = np.append(theta_grid, theta_grid[0])
    theta_poly = np.concatenate([theta_closed, theta_closed[::-1]])

    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(8.5, 9.2))
    fig.patch.set_facecolor("#111111")
    ax.set_facecolor("#111111")
    fig.subplots_adjust(top=0.84, bottom=0.17, left=0.08, right=0.84)

    ax.set_ylim(0, float(stacked_r[-1].max()) * 1.12)
    ax.set_yticks([])
    ax.tick_params(colors="white")
    ax.grid(color="#333333", linestyle="--", linewidth=0.6)

    ref_theta = np.linspace(0, 2 * np.pi, 500)
    ax.plot(ref_theta, np.ones_like(ref_theta) * BASE_RADIUS, color="#888888", linestyle=":", linewidth=1.4, label="Base Circle: C = ln(p) (1.0 norm.)")
    ax.text(0.03, BASE_RADIUS * 1.04, "C = 1.0 turn\n(1 avg gap)", color="#aaaaaa", fontsize=8, ha="left", va="bottom")

    layer_lines, layer_polys = [], []
    init_r = np.ones_like(theta_closed) * BASE_RADIUS
    init_xy = np.column_stack([theta_poly, np.concatenate([init_r, init_r[::-1]])])

    for label, _, color in gap_groups:
        (line,) = ax.plot([], [], color=color, linewidth=1.5, label=label)
        poly = ax.fill(init_xy[:, 0], init_xy[:, 1], color=color, alpha=0.28)[0]
        layer_lines.append(line)
        layer_polys.append(poly)

    title_text = fig.text(0.5, 0.95, "", color="white", ha="center", va="top", fontsize=12, fontweight="bold")
    circ_text = fig.text(0.5, 0.915, "", color="#00e5ff", ha="center", va="top", fontsize=10)

    description = (
        "PROGRAM DESCRIPTION\n"
        "- Angle Mapping: Each prime gap g_n = p_(n+1) - p_n is divided by the local mean gap ln(p_n). "
        "Whole turns are discarded and the remainder ((g_n / ln(p_n)) mod 1) is plotted on the circle.\n"
        "- Circumference: One full 360 deg turn equals 1.0 normalized average gap (raw circumference C ~ ln(p_n)). "
        "Gaps larger than ln(p_n) wrap past 360 deg before landing.\n"
        "- Radial Growth & Drift: Each prime pushes the radius outward at its landing angle over a sliding "
        f"window of {effective_window} primes. Distinct petals form for each even gap size (2, 4, 6, ...) and drift clockwise as ln(p_n) grows."
    )
    fig.text(
        0.5, 0.02, description, color="#cccccc", ha="center", va="bottom", fontsize=8.5, linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#1a1a1a", edgecolor="#333333", linewidth=1.0),
    )

    def update(frame):
        prev_r_closed = np.ones_like(theta_closed) * BASE_RADIUS
        for g_idx in range(len(gap_groups)):
            r_closed = np.append(stacked_r[g_idx, frame], stacked_r[g_idx, frame, 0])
            layer_lines[g_idx].set_data(theta_closed, r_closed)
            layer_polys[g_idx].set_xy(np.column_stack([theta_poly, np.concatenate([r_closed, prev_r_closed[::-1]])]))
            prev_r_closed = r_closed

        start_idx = frame * STEP_SIZE
        end_idx = start_idx + effective_window - 1
        p_start = int(primes[start_idx])
        p_end = int(primes[end_idx])
        current_circ = float(local_avg[(start_idx + end_idx) // 2])

        title_text.set_text("Prime Gap Fractional Remainders - Primes " + f"{p_start:,} to {p_end:,}")
        circ_text.set_text("Circle Circumference (1 Full Turn): C = ln(p) ~ " + f"{current_circ:.3f} (Normalized C = 1.0)")
        return layer_lines + layer_polys + [title_text, circ_text]

    ani = FuncAnimation(fig, update, frames=num_frames, interval=16, blit=False, repeat=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.05), facecolor="#1e1e1e", edgecolor="#444444", labelcolor="white", fontsize=8.5)
    plt.show()
