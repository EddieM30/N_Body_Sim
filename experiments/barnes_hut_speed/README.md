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
- What gets timed: A force evaluation, meaning one call of each function, so the tree's build is included. A leapfrog step started from scratch is two force evaluations plus a little array work (inside a longer run the integrator now reuses the previous step's accelerations, so a step there is one evaluation; this experiment resets the simulation before every run, so it always times the two-evaluation case), so as a check I will also time one full step at N = 1000 for each version and expect about twice the force time.
- Repeats per measurement and which number I report: 5 repeats, and I report the minimum, since it is the least affected by other programs on the laptop. (Added after the predictions: I also ran the whole script as 5 consecutive launches and report the median, across launches, of each launch's minimum. See Results.)
- For the one-step check, the simulation is put back to its starting positions and velocities before every timed step (and before the warm-up), outside the timer, so every repeat times the same configuration.
- Machine: Intel Core i5-8365U laptop (4 cores, 8 threads, 1.6 GHz base clock), 7.7 GB RAM, Windows 11 Home. Python 3.13.5 (64-bit) and NumPy 2.5.2.

## Validation

Before timing anything, I check that the tree and brute force compute the same physics on the systems I will time:

- **Exactness:** At `theta = 0` the tree never approximates, so it should match brute force to rounding. I check this at N = 100 only, because at `theta = 0` the tree does every pair calculation in pure Python and is far too slow at larger N. The largest difference should be below 1e-9, since my existing tests see about 1e-16.
- **Approximation error:** At each `theta` I will time (0.25, 0.5, 1.0), for every N, I compute the largest difference between the tree's and brute force's accelerations, divided by the largest brute-force acceleration. I report this number next to the timings. A run counts as valid if it is below 0.05 (5%). If the error is large, the speedup at that `theta` does not mean much, so I would note that.

## Limitations

2D only. The tree is pure Python, so the crossover point says nothing about a compiled implementation. Timings are from one machine. Each N uses a single random system (seed 42), so I have not measured how much the result depends on the particular positions and masses. N stops at 5,000, so for the `theta` values that have not crossed over by then (0.25, and 0.5 only barely), anything past that range is extrapolation.

## Results

### Data and conditions

The numbers below come from 5 consecutive launches of `barnes_hut_vs_brute_force_speed_check.py`, run one after another from PowerShell with VS Code closed. Each launch stores its rows in `results.db` (tables `force_results` and `step_results`, grouped by the launch's `date_time`). I report the median across the 5 launches of each launch's minimum of 5 repeats. Across launches, every reported time was within 9% of its median (the worst case, 8.9%, is the very short N = 100 brute-force time; all the others are within 8%).

**A sixth launch is in the database but is not in these numbers.** It is the earliest one (`2026-12-26T16:32:37 UTC`), a test launch that I ran before I closed VS Code and switched to PowerShell, so it was not run under the same conditions as the other five. I excluded it because of those conditions, not because of what it showed. Apart from one number, its times are within about 5% of the five-launch medians. The exception is its brute-force step time at N = 1000: 0.366 s, which is 60% above the median, against 0.223 to 0.232 s in each of the five. That one number made its step speedups look better than they are (0.28x, 0.70x and 1.84x, against 0.18x, 0.43x and 1.09x below). I do not know the cause of that single slow measurement.

### Validation

- The exactness check at `theta = 0`, N = 100 passed. The script asserts the error is below 1e-9 at the start of every launch.
- Every one of the 12 N and `theta` combinations is under the 5% error limit. The largest error is 2.27% (N = 100, `theta` = 1.0). Errors are identical in every launch because the systems are seeded. The speedups below all count as valid.

### One force evaluation

Speedup at a glance (brute-force time divided by tree time, so above 1 means the tree is faster):

| N | theta 0.25 | theta 0.5 | theta 1.0 |
|---:|---:|---:|---:|
| 100 | 0.05x | 0.09x | 0.18x |
| 1,000 | 0.17x | 0.42x | **1.07x** |
| 2,500 | 0.31x | 0.83x | **2.28x** |
| 5,000 | 0.51x | **1.44x** | **4.09x** |

Bold marks the tree winning. The full numbers, with times rounded to 3 significant figures (unrounded values are in `results.db`):

| N | brute force (s) | theta | tree (s) | speedup | error |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.000994 | 0.25 | 0.0193 | 0.05x | 0.0212% |
| | | 0.5 | 0.0114 | 0.09x | 0.261% |
| | | 1.0 | 0.00555 | 0.18x | 2.27% |
| 1,000 | 0.114 | 0.25 | 0.666 | 0.17x | 0.00355% |
| | | 0.5 | 0.271 | 0.42x | 0.0225% |
| | | 1.0 | 0.106 | 1.07x | 0.497% |
| 2,500 | 0.700 | 0.25 | 2.23 | 0.31x | 0.00135% |
| | | 0.5 | 0.845 | 0.83x | 0.0256% |
| | | 1.0 | 0.307 | 2.28x | 0.0707% |
| 5,000 | 2.82 | 0.25 | 5.50 | 0.51x | 0.00194% |
| | | 0.5 | 1.97 | 1.44x | 0.0378% |
| | | 1.0 | 0.691 | 4.09x | 0.323% |

The brute-force time depends only on N, so it is shown once per group. Brute force grows by about 4.0x when N doubles from 2,500 to 5,000. The tree grows by about 2.3x at `theta` = 1.0 and 2.5x at `theta` = 0.25 over the same doubling, which is why the gap closes as N grows.

### One full step at N = 1000

| theta | brute-force step (s) | tree step (s) | step speedup | brute, 2 force calls (s) | tree, 2 force calls (s) |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.229 | 1.31 | 0.18x | 0.227 | 1.33 |
| 0.5 | 0.229 | 0.532 | 0.43x | 0.227 | 0.542 |
| 1.0 | 0.229 | 0.210 | 1.09x | 0.227 | 0.212 |

The last two columns are twice the single force-evaluation time at N = 1000, for comparison with the measured step times.

A step costs about twice a force evaluation for both versions (within about 2%), as I expected, and the step speedups match the force-evaluation speedups at N = 1000 (0.17x, 0.42x, 1.07x). So the force-evaluation result carries over to the simulator. The step check is timing only: its accuracy rests on the force-level validation above, which used the same N, `theta` values and systems. These step timings were taken before the integrator reused accelerations between steps. The experiment resets the simulation before each run, so it still times the two-evaluation case. In a longer run a step costs about one force evaluation, not two, for both versions, so the step speedups stay the same and every run gets about twice as fast.

### Predictions

- **Crossover at N = 2,500: depends on `theta`, and I did not specify one.** By log interpolation between measured points: about N = 900 at `theta` = 1.0 (much earlier than predicted), about N = 3,200 at `theta` = 0.5 (about 25% later), and no crossover by N = 5,000 at `theta` = 0.25 (0.51x there). These are estimates between measured points, not measurements.
- **Speedup of 5x at N = 5,000: missed.** The largest is 4.09x at `theta` = 1.0. At `theta` = 0.5 it is 1.44x and at `theta` = 0.25 it is 0.51x. The 4.09x is at the loosest `theta` I tested, though its error (0.32%) is well within the 5% limit.

My guess had no reasoning behind it ("Totally guessing lol"), and I have not profiled the tree, so I have no tested explanation for why the real numbers differ.
