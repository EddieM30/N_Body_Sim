import time
import numpy as np
from nbody.helper_functions import build_rand_system, timer
from nbody.barnes_hut_3d_numba import compute_accelerations_barnes_hut_3d_flat, build_tree, fill_acceleration_array


SEED = 33


def one_pass(system, theta):
    """Build, zeros, fill in order, timing each step. Same work as the full call."""
    t0 = time.perf_counter()
    tree, counter = build_tree(system.positions, system.masses)
    t1 = time.perf_counter()
    acc = np.zeros((len(system.positions), 3))
    t2 = time.perf_counter()
    fill_acceleration_array(acc, system.positions, system.masses,
                            tree[0], tree[1], tree[2], tree[3], tree[4], tree[5], tree[6],
                            counter, 1, 1e-20, theta)
    t3 = time.perf_counter()
    return t1 - t0, t2 - t1, t3 - t2


def special_timer(system, theta):
    one_pass(system, theta)  # untimed warm-up
    builds, zeros, fills, totals = [], [], [], []
    for _ in range(5):
        b, z, f = one_pass(system, theta)
        builds.append(b)
        zeros.append(z)
        fills.append(f)
        totals.append(b + z + f)
    return builds, zeros, fills, totals


if __name__ == "__main__":
    N = 5000
    system = build_rand_system(N, SEED)

    print(f"N={N}  (all times in ms, min of 5)")
    print("theta   build   zeros    fill   hand-rolled total   full call")
    for theta in [0.25, 0.5, 1.0]:
        builds, zeros, fills, totals = special_timer(system, theta)
        full = min(timer(lambda: compute_accelerations_barnes_hut_3d_flat(
            system, 1, 1e-20, theta)))
        print(f"{theta:<6}  {min(builds)*1e3:6.1f}  {min(zeros)*1e3:6.2f}  "
              f"{min(fills)*1e3:6.1f}  {min(totals)*1e3:17.1f}  {full*1e3:9.1f}")
