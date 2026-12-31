# Compiled Barnes-Hut Speed

## Question

How much faster is the compiled, array-based 3D Barnes-Hut tree (numba, with the force queries run in parallel) than the direct N^2 force calculation, at what number of bodies does it overtake brute force, and how does it compare with the pure-Python 3D tree it replaces?

## Hypothesis

Written before running anything.

- **Crossover point at theta = 1.0 (the N where the compiled tree first beats brute force):** below N = 500
- **Speedup over brute force at N = 5,000, theta = 1.0:** about 240x to 480x
- **Speedup over the pure-Python 3D tree at N = 2,500, theta = 0.5:** 55x to 110x
- **Why:** The cost model. Brute force does about `N^2` units of work. The tree does about `2 N log N` units (one pass of `N log N` to build the tree and one to query every body), each unit costing `c` times as much as one brute-force pair calculation. The two are equal when `c = N / (2 log10 N)`, which I call the break-even constant. It grows with N:

  | N | break-even `c` |
  |---:|---:|
  | 100 | 25 |
  | 500 | 93 |
  | 1,000 | 167 |
  | 5,000 | 676 |

  The tree wins at a given N if its real `c` is below the break-even value for that N.

  **Baseline from the 2D experiment.** I computed `c` for the pure-Python 2D tree at theta = 1.0 from the measured times in `experiments/barnes_hut_speed/README.md`, as `(tree time / brute-force time) x N / (2 log10 N)`:

  | N | `c` (pure-Python 2D tree) |
  |---:|---:|
  | 100 | 140 |
  | 1,000 | 155 |
  | 2,500 | 161 |
  | 5,000 | 166 |

  The average is about 155. It barely changes over a 50-fold range of N, which is what the model predicts if the tree scales like `N log N`. It creeps up by about 20% across the range, so the real cost grows slightly faster than `N log N`, and the N = 100 value is the least reliable (brute force takes under a millisecond there). I treat 155 as the baseline near N = 1,000 to 5,000. Only the 2D tree was measured, and the 3D tree does somewhat more work per node.

  Compiling should shrink `c` a lot, and I expect it to be under 93, which puts the crossover below N = 500. My starting point is the baseline of about 155 divided by my guess for how many times faster the compiled tree is than the pure-Python one. I guess that compiling makes the tree 55x to 110x faster than the pure-Python tree, which gives `c` = 155 / 55 = about 2.8 down to 155 / 110 = about 1.4. The speedup over brute force at size N is `N / (2 c log10 N)`, and with 2 log10(5,000) = 7.4 that is about 5,000 / (7.4 x 2.8) = 240x for `c` = 2.8 and about 480x for `c` = 1.4. (At N = 10,000, if I get to run it, the same range gives about 440x to 890x.)

  Two things follow from such a small `c`. First, with log base 10 the break-even constant never drops below about 3.1, so the model says the tree wins at every N and cannot locate the crossover. The real crossover is set by fixed costs the model leaves out (allocating the arrays, calling into compiled code, starting the threads), so "below N = 500" is a guess that the extra low-N points will test. Second, the speedup range implies the whole tree call (build included) takes only about 6 to 12 ms at N = 5,000 if brute force takes about 3 s. The build is serial and only the queries run in parallel, which the model does not include, so if the measured speedup falls short of my range, that is the first explanation to check.

  This model is rough. It treats the cost as one `N log N` curve and ignores theta (the predictions above are for theta = 1.0). It also ignores that the build is serial while the query runs on 8 threads, so the real `c` is a mix of the two. After the run I compute the actual `c` from the timings as `(tree time / brute-force time) x N / (2 log10 N)` and compare it with the table.

Note on how blind these are: before writing them I had already seen a few single, unrepeated timings from a quick check at theta = 0.5 (about 0.015 s at N = 1,000 and 0.05 s at N = 2,500 for the compiled tree, against 0.72 s and 2.7 s for the pure-Python tree). So the predictions are not fully blind, especially the speedup over the pure-Python tree. Delete this note if you would rather not keep it, but if the predictions turn out suspiciously close, this is why.

## Method

- Compare `compute_accelerations` (brute force) against `compute_accelerations_barnes_hut_3d_flat` (the compiled tree) on the same systems. The pure-Python `compute_accelerations_barnes_hut_3d` is timed too, at the smaller N only, since it is slow.
- Random 3D positions from `build_rand_system` with a fixed seed, so every run uses the same systems. Positions are uniform in the box 1 to 100 on all three axes.
- Values of N: 100, 1,000, 2,500, 5,000 (the same as the 2D speed experiment, so the two can be compared), plus 200, 300 and 500 to locate the crossover, which I predicted is below N = 500. A first test run showed the tree already ahead at N = 100, so I also added 10, 25, 50 and 75. The full list that was run is 10, 25, 50, 75, 100, 200, 300, 500, 1,000, 2,500, 5,000. N = 10,000 was planned if brute force fits in memory (brute force needs N x N pairwise arrays, and the laptop has 7.7 GB), but has not been run.
- The pure-Python tree was timed at N = 100, 500, 1,000 and 2,500 only, since it is too slow beyond that.
- `theta`: 0.25, 0.5, 1.0 (the same as the 2D experiment).
- What gets timed: one call of each function, so the tree's build is included. A leapfrog step started from scratch is two force evaluations plus a little array work, so the force-evaluation result carries over to the simulator (this was confirmed in the 2D experiment, within about 2%). Inside a longer run the integrator now reuses the previous step's accelerations, so a step there is one force evaluation and every run is about twice as fast; both versions get this, so the speedup over brute force is unchanged. In a quick check (one run each, 20 steps, in a session with other programs open) the step loop ran 2.24x faster for brute force at N = 500 and 1.89x faster for the compiled tree at N = 5,000 with `theta` = 0.5, close to the 40 against 21 force calls the call counts predict.
- **Compile time is excluded.** Before any timing, each compiled function is called once on a small system (a warm-up call), because numba compiles on the first call. The compile time itself, which can be several seconds, is not part of any reported number. It is reported separately as a one-off cost.
- Repeats per measurement and which number I report: 5 repeats, and I report the minimum, then the median of that across 5 consecutive launches of the script, as in the 2D experiment.
- Where the time goes: at N = 5,000 and all three thetas I also time the three steps of one force evaluation (`build_tree`, making the zeroed result array, and the parallel force loop `fill_acceleration_array`) one after another inside the same repetition, so the force loop always runs on the tree that was just built. This is a separate script (`build_vs_query_timing.py`) and it prints its results instead of storing them. It shows how much of the total is still serial.
- Threads: numba uses all 8 logical threads by default. As an extra, I rerun the compiled tree at N = 5,000 with `NUMBA_NUM_THREADS=1` to separate the benefit of compiling from the benefit of running in parallel.
- Machine: Intel Core i5-8365U laptop (4 cores, 8 threads, 1.6 GHz base clock), 7.7 GB RAM, Windows 11 Home. Python 3.13.5 (64-bit), NumPy 2.5.2, numba 0.68.1.

## Validation

Before timing anything, I check that the compiled tree computes the same physics:

- **Exactness:** At `theta = 0` the tree never approximates, so it should match brute force to rounding. I check this at N = 100 (and the script asserts it at the start of every launch). The largest relative difference should be below 1e-9; the existing tests see about 1e-15.
- **Match with the pure-Python tree:** At each `theta` I time, the compiled tree should match the pure-Python 3D tree on the same system to rounding, since they make the same approximation decisions. A row counts as valid if the largest relative difference is below 1e-9 (the same limit as the `theta = 0` check). The tests already check this at N = 100.
- **Approximation error against brute force:** For every N and `theta`, the largest difference between the tree's and brute force's accelerations divided by the largest brute-force acceleration. A run counts as valid if it is below 0.05 (5%), the same limit as before. If the error is large, the speedup at that `theta` does not mean much, and I would say so.

## Limitations

- **One machine.** Everything ran on one 4-core laptop. The numbers depend on its core count and clock speed (a laptop chip can also slow down when hot), so the speedups are not portable. The ratios are more likely to carry over than the milliseconds.
- **Uniform random positions only.** Real systems (a galaxy, a cluster) are clustered, which makes the tree deeper and the work per body uneven, so these speedups may not carry over.
- **One random system per N (seed 33).** The effect of the particular positions and masses is not measured. The 3D accuracy experiment found the error varied a lot between seeds, and it shows here: the `theta` = 1.0 rows at N = 200, 300, 500 and 1,000 are invalid (error above 5%) for this seed, so those speedups mean little.
- **Compile time is excluded.** The first call in a fresh session is slow, and the one-off compile time was not measured. Whether this matters depends on how the simulator is run: a long run hides it, a short script does not. `cache=True` stores the compiled code on disk, but a fresh install or a source change compiles again.
- **The tree build is serial.** In the main results, at N = 5,000 it cost about 34 ms at every `theta`, which is 86% of the call at `theta` = 1.0. Compiling the build loop cut that to about 16 ms (76% of the call at `theta` = 1.0), but it is still serial, so the parallel query cannot speed that case up much further. The build-against-query split was measured at one N only.
- **N stops at 5,000.** That is the largest value I ran brute force on (N = 10,000 was not run), so any statement beyond it is extrapolation. The pure-Python tree was only compared up to N = 2,500.
- **An unexplained timing.** Brute force at N = 200 (9.4 ms) takes almost as long as at N = 300 (10.3 ms) in every launch. I did not find the cause, so I would not read much into the brute-force times in that range.
- **Timing, not accuracy.** Speedups are only quoted for rows that pass the 5% error check. Nothing here measures whether a given error is acceptable for a simulation, which depends on what the simulation is for.

## Results

### Data and conditions

The numbers come from 5 consecutive launches of `speed_check.py` (UTC start times 16:27:05 to 16:35:47 on 2026-12-30, about two minutes apart). Each launch stores its rows in `results.db` (tables `force_results` and `python_tree_results`, grouped by the launch's `date_time`), and the database holds exactly these 5 launches. In each launch, `timer` makes one untimed warm-up call and then 5 timed repeats, and the launch stores the minimum. I report the median across the 5 launches of each launch's minimum. Compile time is not in any number, because of the warm-up call and the physics check that runs first in every launch.

Run conditions: the 5 launches ran back to back from a single PowerShell loop, with VS Code closed.

Across launches, every reported time is within 10% of its median, except the brute-force time at N = 25 (13.1%).

### Validation

- The exactness check at `theta = 0`, N = 100 passed. The script asserts the error is below 1e-9 at the start of every launch.
- **The compiled tree and the pure-Python tree agree.** The largest relative difference over all 12 N and `theta` combinations is 9.9e-16, so the compiled tree computes the same thing, including the same approximation decisions.
- **Four rows at `theta` = 1.0 are over the 5% error limit** (marked `*` below): N = 200 (7.0%), N = 300 (8.4%), N = 500 (20.4%) and N = 1,000 (7.9%). The errors are identical in every launch because the systems are seeded. They come from this particular random system (seed 33), not from the compiled tree, which matches the pure-Python tree. The 3D accuracy experiment found the same 7.9% for seed 33 at N = 1,000. The speedups in those four rows do not count as valid, and I leave them out of the conclusions. Everything else is under the limit; the largest of the valid errors is 3.0% (N = 100, `theta` = 1.0).

### One force evaluation: compiled tree against brute force

Speedup at a glance (brute-force time divided by tree time, so above 1 means the tree is faster). Bold marks the tree winning, and `*` marks a row whose error is over 5%:

| N | theta 0.25 | theta 0.5 | theta 1.0 |
|---:|---:|---:|---:|
| 10 | 0.41x | 0.43x | 0.44x |
| 25 | 0.74x | 0.75x | 0.76x |
| 50 | **1.16x** | **1.22x** | **1.26x** |
| 75 | **1.74x** | **1.82x** | **1.90x** |
| 100 | **2.31x** | **2.37x** | **2.52x** |
| 200 | **5.26x** | **5.88x** | **6.53x** \* |
| 300 | **3.58x** | **4.09x** | **4.73x** \* |
| 500 | **4.95x** | **6.49x** | **7.69x** \* |
| 1,000 | **7.82x** | **11.9x** | **15.0x** \* |
| 2,500 | **14.0x** | **26.4x** | **35.4x** |
| 5,000 | **22.7x** | **49.8x** | **68.7x** |

The full numbers, with times rounded to 3 significant figures (unrounded values are in `results.db`):

| N | brute force (s) | theta | tree (s) | speedup | error |
|---:|---:|---:|---:|---:|---:|
| 10 | 5.47e-05 | 0.25 | 0.000134 | 0.408x | 7.35e-15% |
| 10 |  | 0.5 | 0.000127 | 0.43x | 0.0366% |
| 10 |  | 1.0 | 0.000125 | 0.437x | 2.71% |
| 25 | 0.00017 | 0.25 | 0.000231 | 0.738x | 0.00144% |
| 25 |  | 0.5 | 0.000226 | 0.754x | 0.0557% |
| 25 |  | 1.0 | 0.000225 | 0.756x | 0.359% |
| 50 | 0.000502 | 0.25 | 0.000432 | 1.16x | 0.00468% |
| 50 |  | 0.5 | 0.000412 | 1.22x | 0.0656% |
| 50 |  | 1.0 | 0.000399 | 1.26x | 1.46% |
| 75 | 0.00109 | 0.25 | 0.000629 | 1.74x | 0.0106% |
| 75 |  | 0.5 | 0.000601 | 1.82x | 0.243% |
| 75 |  | 1.0 | 0.000578 | 1.9x | 1.55% |
| 100 | 0.00191 | 0.25 | 0.000828 | 2.31x | 0.0216% |
| 100 |  | 0.5 | 0.000806 | 2.37x | 0.322% |
| 100 |  | 1.0 | 0.000758 | 2.52x | 2.96% |
| 200 | 0.00937 | 0.25 | 0.00178 | 5.26x | 0.136% |
| 200 |  | 0.5 | 0.00159 | 5.88x | 1.15% |
| 200 |  | 1.0 | 0.00144 | 6.53x | 7.03% (over 5%) |
| 300 | 0.0103 | 0.25 | 0.00288 | 3.58x | 0.0654% |
| 300 |  | 0.5 | 0.00252 | 4.09x | 1.17% |
| 300 |  | 1.0 | 0.00218 | 4.73x | 8.4% (over 5%) |
| 500 | 0.028 | 0.25 | 0.00567 | 4.95x | 0.0807% |
| 500 |  | 0.5 | 0.00432 | 6.49x | 0.664% |
| 500 |  | 1.0 | 0.00365 | 7.69x | 20.4% (over 5%) |
| 1,000 | 0.111 | 0.25 | 0.0142 | 7.82x | 0.112% |
| 1,000 |  | 0.5 | 0.00929 | 11.9x | 0.75% |
| 1,000 |  | 1.0 | 0.00741 | 15x | 7.87% (over 5%) |
| 2,500 | 0.678 | 0.25 | 0.0483 | 14x | 0.0253% |
| 2,500 |  | 0.5 | 0.0257 | 26.4x | 0.174% |
| 2,500 |  | 1.0 | 0.0192 | 35.4x | 2.59% |
| 5,000 | 2.75 | 0.25 | 0.121 | 22.7x | 0.0243% |
| 5,000 |  | 0.5 | 0.0552 | 49.8x | 0.248% |
| 5,000 |  | 1.0 | 0.04 | 68.7x | 2.02% |

The brute-force time depends only on N, so it is shown once per group. One oddity: brute force at N = 200 (9.4 ms) takes almost as long as at N = 300 (10.3 ms), so the speedup drops between N = 200 and N = 300. It happens in every launch (the spread at N = 200 is 7%), so it is not a one-off, and I do not know the cause.

### The cost model: measured `c`

The README's model says the tree does about `2 N log10 N` units of work, each costing `c` times a brute-force pair calculation. Here is the measured `c` for each N and `theta`, from `(tree time / brute-force time) x N / (2 log10 N)`:

| N | theta 0.25 | theta 0.5 | theta 1.0 |
|---:|---:|---:|---:|
| 10 | 12.2 | 11.6 | 11.4 |
| 25 | 12.1 | 11.9 | 11.8 |
| 50 | 12.7 | 12.1 | 11.7 |
| 75 | 11.5 | 11.0 | 10.6 |
| 100 | 10.8 | 10.5 | 9.9 |
| 200 | 8.3 | 7.4 | 6.7 \* |
| 300 | 16.9 | 14.8 | 12.8 \* |
| 500 | 18.7 | 14.3 | 12.1 \* |
| 1,000 | 21.3 | 14.0 | 11.1 \* |
| 2,500 | 26.2 | 14.0 | 10.4 |
| 5,000 | 29.8 | 13.6 | 9.8 |

At `theta` = 1.0 and 0.5, `c` is nearly constant from N = 10 to N = 5,000 (about 10 to 12 at 1.0, and 14 at 0.5 once N is above 300), so the tree scales like `N log N` over a 500-fold range of N, as the model says. At `theta` = 0.25, `c` climbs from 12 to 30 as N grows, so the tight setting costs more than `N log N` at the larger sizes.

### Compiled tree against the pure-Python tree

| N | theta | pure-Python tree (s) | compiled tree (s) | speedup | difference between the two |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.25 | 0.0347 | 0.000824 | 42.1x | 4.4e-16 |
| 100 | 0.5 | 0.0219 | 0.000793 | 27.6x | 3.6e-16 |
| 100 | 1.0 | 0.00941 | 0.00076 | 12.4x | 1.8e-16 |
| 500 | 0.25 | 0.586 | 0.00568 | 103x | 6.2e-16 |
| 500 | 0.5 | 0.245 | 0.00435 | 56.4x | 4.5e-16 |
| 500 | 1.0 | 0.0759 | 0.00353 | 21.5x | 2.5e-16 |
| 1,000 | 0.25 | 1.81 | 0.0141 | 128x | 9.9e-16 |
| 1,000 | 0.5 | 0.649 | 0.00928 | 69.9x | 9.0e-16 |
| 1,000 | 1.0 | 0.176 | 0.00733 | 24x | 5.4e-16 |
| 2,500 | 0.25 | 7.43 | 0.0484 | 154x | 9.1e-16 |
| 2,500 | 0.5 | 2.22 | 0.026 | 85.5x | 7.8e-16 |
| 2,500 | 1.0 | 0.543 | 0.0193 | 28.2x | 9.1e-16 |

The pure-Python tree was only timed up to N = 2,500. The difference column is the largest relative difference between the two results over the 5 launches.

The compile speedup depends strongly on `theta`: at N = 2,500 it is 154x at `theta` = 0.25, 85x at 0.5 and 28x at 1.0.

### Build time against query time

At N = 5,000, medians over 5 launches (each launch is the minimum of 5 repeats), run back to back from a PowerShell loop with VS Code and everything else closed. All times in ms. "Hand-rolled" is the build, the zeros array and the force loop run in that order by the timing script; "full call" is `compute_accelerations_barnes_hut_3d_flat` timed the usual way.

| theta | build | force loop (query) | hand-rolled total | full call | build share of full call | query share |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 34.1 | 83.5 | 117.9 | 118.5 | 29% | 70% |
| 0.5 | 34.3 | 20.6 | 55.0 | 55.6 | 62% | 37% |
| 1.0 | 34.1 | 4.5 | 38.9 | 39.8 | 86% | 11% |

- **The pieces add up.** The hand-rolled total is within 0.5% to 2% of the full call at every theta (the zeros array takes about 0.01 ms), so the wrapper hides nothing.
- **The serial build is a fixed cost of about 34 ms, whatever theta is.** The query shrinks as theta loosens, so the build takes a larger share: 29% at theta 0.25 and 86% at theta 1.0. This confirms the guess I could not test before: the build is what limits the compiled speedup at loose theta. At theta 1.0, brute force at N = 5,000 takes about 2.7 s (68.7 times the full call), so even a free query would leave a call of 34 ms, a speedup of about 80x instead of 68.7x. Only making the build faster could move the number much.
- **The first attempt was wrong, and why.** I first timed `build_tree` alone, repeated back to back, and the force loop alone on one prebuilt tree. That gave a build of about 22 ms, and build plus query covered only 51% to 83% of the full call, with a gap of about 26 ms at every theta. The gap was constant, so it was not the query. Timing the steps in the order a real call runs them gives a build of 34 ms, so the back-to-back loop understated the build. My guess is memory reuse between repeated builds, but I did not test that. The files from that first attempt are kept in the repository as the record of it: `build_query_split.py` is the script and `results1.db` holds its 15 rows (5 launches times 3 thetas, table `results1`). In that table `build_times`, `acc_results` and `full_call` are the three separately timed pieces in seconds, `time_ratio` is build divided by full call, and `similarity` is (build plus query) divided by full call. Its medians were a build of about 22 ms and similarity of 0.83, 0.65 and 0.51 at theta 0.25, 0.5 and 1.0. Do not use those rows for the build share; use the table above. That first attempt was run in a different state of the laptop (its full call at theta 0.25 was 153 ms against 118.5 ms here), so the two sets of numbers should not be mixed.
- **Caveat:** these three rows are one N, one seed and one machine, and the numbers are printed from the script rather than stored in `results.db`.

### After compiling the build loop

The build was a Python loop calling the compiled `insert` once per body, so every one of the 5,000 calls crossed from Python into numba. I moved that loop into a compiled function (`loop_over_bodies`); `build_tree` itself still allocates the arrays and does the retry with doubled capacity in Python. The tree is identical (all 67 tests pass), and I re-ran the same script (`build_vs_query_timing.py`) on the same system. Medians over 5 launches from a PowerShell loop on a quiet machine, times in ms, "before" being the table above:

| theta | build before | build after | query | full call before | full call after | build share after |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 34.1 | 15.7 | 83.3 | 118.5 | 100.0 | 16% |
| 0.5 | 34.3 | 16.2 | 20.6 | 55.6 | 37.8 | 43% |
| 1.0 | 34.1 | 16.3 | 4.5 | 39.8 | 21.5 | 76% |

- **The build is about 2.1x to 2.2x faster, and nothing else changed.** The query times are the same as before, so the gain is all in the build. The hand-rolled total is again within about 1.5% of the full call.
- **I predicted more than I got.** I guessed most of the build was the Python-to-numba calls and that it would fall to a few ms. It only halved, so about half of the old build was call overhead and the other 16 ms is the compiled `insert` work itself, which is still serial. I have not profiled what in `insert` takes that time.
- **The build is still the biggest single cost at loose theta**: 76% of the call at theta 1.0.
- **Effect on the speedup over brute force at N = 5,000:** brute force takes about 2.7 s (from the speedups in the main table), so the full call of 21.5 ms at theta 1.0 is roughly 125x, up from 68.7x, and about 73x at theta 0.5 and 27x at theta 0.25. I did not re-time brute force, so these are estimates from the earlier brute-force time, not stored results. The tables in the Results sections above were measured before this change and have not been re-run. The first prediction miss (240x to 480x) is still a miss, with about 125x being the best so far.

### Not measured yet

These were planned in the Method section but have not been run: the 1-thread run, the one-off compile time, and N = 10,000.

### Predictions

- **Crossover below N = 500 at `theta` = 1.0: held.** The tree is slower than brute force at N = 10 (0.44x) and N = 25 (0.76x) and faster from N = 50 (1.26x), at every `theta`. Interpolating in log N between 25 and 50, the crossover is at about N = 35 to 40, depending on `theta`. That is an estimate between measured points. The model said the tree would win at every N, and it does not at very small N, which is what the fixed costs (allocation, calls into compiled code, thread startup) do.
- **Speedup over the pure-Python 3D tree at N = 2,500, `theta` = 0.5, predicted 55x to 110x: held.** It is 85x.
- **Speedup over brute force at N = 5,000, `theta` = 1.0, predicted 240x to 480x: missed.** It is 68.7x (valid, 2.0% error), about 3.5 times below the bottom of my range. I predicted a tree call of 6 to 12 ms and it takes 40 ms.

**Why the third prediction missed while the second held.** The model itself is fine: the `c` it produces from the right inputs matches the measured `c`. The inputs I used were wrong in two ways:

- I took the baseline `c` of 155 from the 2D pure-Python tree. For the 3D pure-Python tree at N = 2,500 and `theta` = 1.0, `c` is about 294 (pure-Python tree 0.543 s against brute force 0.678 s), about 1.9 times higher. The README did warn that the 3D tree does more work per node.
- I guessed the compile speedup as 55x to 110x, which is a number for `theta` = 0.5 (it was 85x there), and then used it at `theta` = 1.0, where the measured speedup is only 28x.

With the right inputs, `c` for the compiled tree at N = 2,500 and `theta` = 1.0 is 294 / 28.2 = 10.4, and the measured value is 10.4.

**Why the compile speedup is smaller at loose `theta`: the serial build.** At loose `theta` the query is cheap, so the part that compiling helps least takes a larger share of the time. The build is a serial Python loop that calls the compiled `insert` once per body. The build-against-query measurement above confirms this: at N = 5,000 the build is about 34 ms at every theta, which is 86% of the call at `theta` = 1.0 and 29% at `theta` = 0.25.
