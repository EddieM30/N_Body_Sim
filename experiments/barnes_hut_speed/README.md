# Barnes-Hut Speed

## Question

At what number of bodies does the Barnes-Hut tree become faster than the direct N^2 force calculation in this simulator, and how much faster is it at larger sizes?

## Hypothesis

Written before running anything.

- **Crossover point (the N where the tree first beats brute force):** 2500
- **Speedup at the largest N I test:** by a factor of 5 at N = 5,000
- **Why:** Totally guessing lol

## Method

- Compare `compute_accelerations` (brute force) against `compute_accelerations_barnes_hut` on the same systems.
- Random positions from a fixed seed, so every run uses the same systems. All z = 0, since the tree is 2D.
- Values of N: 100, 1000, 2500, 5,000
- `theta`: 0.25, 0.5, 1.0
- What gets timed: A force evaluation, meaning one call of each function, so the tree's build is included. A full leapfrog step is two force evaluations plus a little array work, so as a check I will also time one full step at N = 1000 for each version and expect about twice the force time.
- Repeats per measurement and which number I report: 5 repeats, and I report the minimum, since it is the least affected by other programs on the laptop.
- Machine: Intel Core i5-8365U laptop (4 cores, 8 threads, 1.6 GHz base clock), 7.7 GB RAM, Windows 11 Home. Python 3.13.5 (64-bit) and NumPy 2.5.2.

## Validation

Before timing anything, I check that the tree and brute force compute the same physics on the systems I will time:

- **Exactness:** At `theta = 0` the tree never approximates, so it should match brute force to rounding. I check this at N = 100 only, because at `theta = 0` the tree does every pair calculation in pure Python and is far too slow at larger N. The largest difference should be below 1e-9, since my existing tests see about 1e-16.
- **Approximation error:** At each `theta` I will time (0.25, 0.5, 1.0), for every N, I compute the largest difference between the tree's and brute force's accelerations, divided by the largest brute-force acceleration. I report this number next to the timings. A run counts as valid if it is below 0.05 (5%). If the error is large, the speedup at that `theta` does not mean much, so I would note that.

## Limitations

2D only. The tree is pure Python, so the crossover point says nothing about a compiled implementation. Timings are from one machine.

## Results

Not run yet.
