import sqlite3
from pathlib import Path
from datetime import datetime, timezone
import time
import numpy as np
from nbody.forces import compute_accelerations
from nbody.helper_functions import build_rand_system, timer
from nbody.barnes_hut_3d_numba import compute_accelerations_barnes_hut_3d_flat, build_tree, fill_acceleration_array


SEED = 33


def run_for_n(N, thetas):
    system = build_rand_system(N, SEED)

    tree, counter = build_tree(system.positions, system.masses)
    acc_arr = np.zeros((N, 3))

    fill_acc_time = fill_acceleration_array(acc_arr, system.positions, system.masses,
                                            tree[0], tree[1], tree[2], tree[3], tree[4], tree[5], tree[6], counter, 1, 1e-20, 0.25)
    full_call_time = compute_accelerations_barnes_hut_3d_flat(
        system, 1, 1e-20, 0.25)

    build_results = []
    acc_results = []
    full_call_results = []
    acc_arr = np.zeros((N, 3))
    for theta in thetas:
        build_tree_time = min(
            timer(lambda: build_tree(system.positions, system.masses)))
        fill_acc_time = min(timer(lambda: fill_acceleration_array(acc_arr, system.positions, system.masses,
                                                                  tree[0], tree[1], tree[2], tree[3], tree[4], tree[5], tree[6], counter, 1, 1e-20, theta)))
        full_call_time = min(
            timer(lambda: compute_accelerations_barnes_hut_3d_flat(system, 1, 1e-20, theta)))
        build_results.append(build_tree_time)
        acc_results.append(fill_acc_time)
        full_call_results.append(full_call_time)

    results = []
    for i, theta in enumerate(thetas):
        result = [build_results[i] / full_call_results[i],
                  (acc_results[i] + build_results[i]) / full_call_results[i]]

        results.append(result)

    return build_results, acc_results, full_call_results, results


if __name__ == "__main__":
    dateTime = datetime.now(timezone.utc).isoformat()
    N = 5000

    thetas = [0.25, 0.5, 1.0]

    results = []

    build_results, acc_results, full_call, result = run_for_n(N, thetas)

    for i, r in enumerate(result):
        dicti = {"date_time": dateTime, "N": N,
                 "theta": thetas[i], "build_times": build_results[i], "acc_results": acc_results[i], "full_call": full_call[i], "time_ratio": r[0], "similarity": r[1]}
        results.append(dicti)
    script_dir = Path(__file__).resolve().parent

    db_path = script_dir / "results1.db"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("""
                CREATE TABLE IF NOT EXISTS results1(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date_time TEXT,
                N INTEGER,
                theta FLOAT,
                build_times FLOAT,
                acc_results FLOAT,
                full_call FLOAT,
                time_ratio FLOAT,
                similarity FLOAT
                )
                """)

        for row in results:
            cursor.execute("""
                    INSERT INTO results1(date_time, N, theta, build_times, acc_results, full_call, time_ratio, similarity)
                    VALUES(:date_time, :N, :theta, :build_times, :acc_results, :full_call, :time_ratio, :similarity)
                    """, row)
