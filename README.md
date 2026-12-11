# PrimeFlower
A moving flower created by wrapping prime number around a circle

### PROGRAM DESCRIPTION

* **Angle Mapping:** Each prime gap $g_n = p_{n+1} - p_n$ is divided by the local mean gap $\ln(p_n)$. Whole turns are discarded and the remainder $((g_n / \ln(p_n)) \bmod 1)$ is plotted on the circle.
* **Circumference:** One full $360^\circ$ turn equals $1.0$ normalized average gap (raw circumference $C \sim \ln(p_n)$). Gaps larger than $\ln(p_n)$ wrap past $360^\circ$ before landing.
* **Radial Growth & Drift:** Each prime pushes the radius outward at its landing angle over a sliding window of `{effective_window}` primes. Distinct petals form for each even gap size ($2, 4, 6, \dots$) and drift clockwise as $\ln(p_n)$ grows.
