# 3D Octree Accuracy

## Question

How close are the 3D Barnes-Hut octree's accelerations to brute force on genuinely 3D systems, at each `theta`, and which `theta` values are safe to use in a later 3D speed experiment? (That experiment has since been run: [compiled Barnes-Hut speed](../compiled_barnes_hut/README.md).)

## Hypothesis

None. This experiment only collects accuracy data for the octree. I did not write predictions first, unlike the speed experiment.

## Method

- Compare `compute_accelerations_barnes_hut_3d` against `compute_accelerations` (brute force) on the same systems.
- Systems come from `build_rand_system`: positions uniform in a 1 to 100 cube on all three axes (not flat), masses uniform from 1 to 100, zero velocities. `G = 1` and `eps = 1e-20` for both functions.
- Seeds: 33, 12, 65, 100 (four different random systems for each N).
- Values of N: 100, 1000, 2500, 5,000
- `theta`: 0.1, 0.25, 0.5, 1.0
- Error metric: the largest absolute difference between the tree's and brute force's accelerations (over all bodies and all three components), divided by the largest absolute brute-force acceleration. This is the same metric as the 2D speed experiment, so the numbers are comparable.
- A run counts as valid if its error is below 0.05 (5%), the same limit as the 2D experiment.
- Brute force is computed once per system and reused for all four `theta` values.
- Everything was run in one launch of `3d_tree_accuracy.py`. It stored 64 rows (4 seeds x 4 values of N x 4 values of `theta`) in `3d_results.db`, table `err_results`, all with the same `date_time` (2026-12-27 UTC).

The octree was already tested before this run: against hand-calculated cases, against brute force at `theta = 0` on a random 3D system, and against the 2D quadtree on flat systems at `theta` 0.5 and 1.0. This experiment measures how large the approximation error is, not whether the tree is correct.

## Results

Largest error across the four seeds (as a percentage of the largest brute-force acceleration). Bold means over the 5% limit.

| theta | N = 100 | N = 1,000 | N = 2,500 | N = 5,000 |
|---:|---:|---:|---:|---:|
| 0.1 | 0.005% | 0.005% | 0.002% | 0.001% |
| 0.25 | 0.09% | 0.11% | 0.03% | 0.02% |
| 0.5 | 0.74% | 0.75% | 0.41% | 0.25% |
| 1.0 | **7.2%** | **7.9%** | 2.6% | 2.0% |

Mean error across the four seeds:

| theta | N = 100 | N = 1,000 | N = 2,500 | N = 5,000 |
|---:|---:|---:|---:|---:|
| 0.1 | 0.002% | 0.002% | 0.001% | 0.0006% |
| 0.25 | 0.04% | 0.05% | 0.03% | 0.01% |
| 0.5 | 0.33% | 0.37% | 0.22% | 0.11% |
| 1.0 | 3.4% | 3.8% | 2.3% | 0.93% |

- **Error grows quickly with `theta`.** From about 1e-5 (as a fraction) at 0.1, to about 1e-3 at 0.25, 1e-2 at 0.5, and several percent at 1.0.
- **Every run at `theta` 0.1, 0.25 and 0.5 is valid** (under 5%). The worst of them is 0.75%.
- **At `theta` 1.0, 2 of the 16 systems are over the limit:** seed 33 at N = 1,000 (7.9%) and seed 100 at N = 100 (7.2%). The other 14 at that `theta` are under it.
- **The seed matters at the high end.** At `theta` 1.0 and N = 1,000, the four seeds gave 1.3% (seed 12), 1.9% (seed 100), 4.0% (seed 65) and 7.9% (seed 33). At `theta` 0.5 and below the spread is smaller in absolute terms.
- **Error is lower at larger N.** This is partly a feature of the metric: the largest acceleration usually comes from the closest pair of bodies, which the tree computes exactly, and it gets larger as N grows, so the same absolute error is a smaller fraction.
- **Compared with 2D:** the 2D speed experiment's worst error was 2.27% (N = 100, `theta` 1.0, one system, flat). The worst here at the same setting is 7.2%, and the mean is 3.4%. This is not a like-for-like comparison (one flat system against four 3D systems, different seeds), but it suggests `theta` 1.0 is looser in 3D.

**What this means for later experiments:** `theta` up to 0.5 can be treated as valid on this kind of system. A speedup at `theta` 1.0 should be reported with its error next to it, and a run over 5% should not count as valid.

## Limitations

- One launch, and four seeds per setting. The spread between seeds at `theta` 1.0 is wide, so the exact numbers there are rough; they would change with other seeds.
- The metric is normalized by the largest acceleration, which is dominated by the closest pair. Bodies with small accelerations can have a larger relative error than the table shows.
- Only uniform random positions in a cube. Clustered systems (a galaxy with a dense core, for example) can behave differently, because the tree approximates differently when masses are concentrated.
- Only the error of one force evaluation. It does not measure how errors build up over many leapfrog steps, such as energy drift.
- The octree is pure Python here. Nothing in this experiment depends on speed, so it applies unchanged to a compiled version, provided the compiled version computes the same thing.
