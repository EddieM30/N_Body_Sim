# TODO

Last updated 2027-01-01.

## Done

- [x] 2D Barnes-Hut quadtree, `force_function` hook and [speed experiment](experiments/barnes_hut_speed/README.md)
- [x] 3D octree and [accuracy experiment](experiments/3d_tree_acc/README.md)
- [x] Flat array octree compiled with numba, force queries in parallel, and [speed experiment](experiments/compiled_barnes_hut/README.md)
- [x] Integrator: reuse accelerations between steps to halve force evaluations
- [x] Compile the loop that inserts every body into the octree
- [x] Main README headline for the solar system accuracy experiment

## Open

### Compiled Barnes-Hut measurements

- [ ] 1-thread run at N=5,000
- [ ] One-off compile time
- [ ] N=10,000, if brute force fits in memory
- [ ] Re-run the main speed tables, which were measured before the build loop was compiled

### Cleanup

- [ ] Fill in or remove the empty `OctNode.print_tree` in `barnes_hut_3d.py`
- [ ] Fix or remove the print-only test in `tests/test_circular_orbit.py`
- [ ] Remove the finished TODO comments in `integrators.py` and `tests/test_forces.py`
- [ ] Update the comments in `barnes_hut_3d.py` that still describe the 2D tree ("four subregions", "QuadNode method")

### Next

- [ ] Front end: a real UI for the web demo, then deploy it
- [ ] 3D visualization with pygame
- [ ] Galaxy and dark halo modeling: galactic units, fixed halo potential through `force_function`, initial conditions, faster force code
