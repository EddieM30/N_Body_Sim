# TODO

Branch in progress: `barnes-hut`

## Barnes-Hut speed experiment (`experiments/barnes_hut_speed/`)

- [x] Add validation (theta=0 matches brute force below 1e-9 at N=100; relative error below 0.05 at every timed theta and N)
- [x] Add `error` and `valid` fields to each results row
- [x] Recheck the N=1000 brute force time (it was background load; gone after closing programs)
- [x] Fix the tree lambda and the unused global `N`
- [x] Add the one-step `Simulation` check at N=1000, with the state reset before every timed step
- [x] Save results to `results.db` (SQLite, one timestamp per launch)
- [x] Run 5 consecutive launches from PowerShell and fill in the README Results
- [x] Commit the script, data and README
- [ ] Push `barnes-hut`

## 2D Barnes-Hut wrap-up

- [ ] Update the main README and docs for the tree and `force_function`
- [ ] Add the `force_function` line to the `leap_frog_step` docstring
- [ ] Merge `barnes-hut` into `master`

## Later

- [ ] 3D octree (the tree is 2D only, so it is not equivalent to brute force for the non-planar solar system)
- [ ] Integrator: reuse accelerations between steps to halve force evaluations
- [ ] Main README headline for the solar system accuracy experiment
- [ ] Fix or remove the print-only test in `tests/test_circular_orbit.py`
- [ ] Optional experiment: tree alone at larger N
- [ ] Delete the merged remote branch `solar-system-accuracy-results`
- [ ] Galaxy and dark halo modeling: galactic units, fixed halo potential through `force_function`, initial conditions, faster force code
