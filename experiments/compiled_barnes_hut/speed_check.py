import sqlite3
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from nbody.forces import compute_accelerations
from nbody.helper_functions import build_rand_system, timer
from nbody.barnes_hut_3d_numba import compute_accelerations_barnes_hut_3d_flat
from nbody.barnes_hut_3d import compute_accelerations_barnes_hut_3d


SEED = 33


def run_for_n(N, thetas):
    system = build_rand_system(N, SEED)

    min_brute_time = min(
        timer(lambda: compute_accelerations(system, G=1, eps=1e-20)))
    brute_acc_array = compute_accelerations(system, G=1, eps=1e-20)
    max_brute_acc = np.max(np.abs(brute_acc_array))

    barnes_timelist_per_theta = []
    err_arr = []
    for theta in thetas:
        min_barnes = min(timer(lambda: compute_accelerations_barnes_hut_3d_flat(
            system, G=1, eps=1e-20, theta=theta)))
        barnes_timelist_per_theta.append(min_barnes)

        tree_arr = compute_accelerations_barnes_hut_3d_flat(
            system, G=1, eps=1e-20, theta=theta)

        err = np.max(np.abs(brute_acc_array - tree_arr)) / max_brute_acc
        err_arr.append(err)

    return min_brute_time, zip(barnes_timelist_per_theta, thetas, err_arr)


def run_python_tree_for_n(N, thetas):
    system = build_rand_system(N, SEED)

    compiled_timelist_per_theta = []
    python_timelist_per_theta = []
    err_arr = []
    for theta in thetas:
        min_compiled_time = min(
            timer(lambda: compute_accelerations_barnes_hut_3d_flat(system, G=1, eps=1e-20, theta=theta)))
        min_python = min(timer(lambda: compute_accelerations_barnes_hut_3d(
            system, G=1, eps=1e-20, theta=theta)))

        compiled_acc_array = compute_accelerations_barnes_hut_3d_flat(
            system, G=1, eps=1e-20, theta=theta)
        python_acc_arr = compute_accelerations_barnes_hut_3d(
            system, G=1, eps=1e-20, theta=theta)

        max_compiled_acc = np.max(np.abs(compiled_acc_array))
        max_tree_acc = np.max(np.abs(python_acc_arr))

        python_timelist_per_theta.append(min_python)
        compiled_timelist_per_theta.append(min_compiled_time)

        err = np.max(np.abs(compiled_acc_array - python_acc_arr)
                     ) / max_compiled_acc
        err_arr.append(err)

    return zip(python_timelist_per_theta, compiled_timelist_per_theta, thetas, err_arr)


def physics_sanity_check(N):
    system = build_rand_system(N, SEED)

    sanity_brute = compute_accelerations(system, G=1, eps=1e-20)
    sanity_tree = compute_accelerations_barnes_hut_3d_flat(
        system, G=1, eps=1e-20, theta=0)

    relative_err = np.max(np.abs(sanity_brute - sanity_tree)
                          ) / np.max(np.abs(sanity_brute))

    assert relative_err < 1e-9


if __name__ == "__main__":
    dateTime = datetime.now(timezone.utc).isoformat()
    Ns = [10, 25, 50, 75, 100, 200, 300, 500, 1000, 2500, 5000]
    python_ns = [100, 500, 1000, 2500]

    thetas = [0.25, 0.5, 1.0]

    results = []

    physics_sanity_check(100)

    for N in Ns:
        min_brute_time, barnes_timelist_per_theta = run_for_n(
            N, thetas)
        for times, theta, err in barnes_timelist_per_theta:
            if err <= 0.05:
                err_result = True
            else:
                err_result = False
            dicti = {"date_time": dateTime, "N": N, "theta": theta, "brute_time": min_brute_time,
                     "tree_time": times, "speedup": min_brute_time/times, "error": err, "valid": err_result}
            results.append(dicti)

    python_results = []
    for N in python_ns:
        arr = run_python_tree_for_n(N, thetas)

        for python, compiled, theta, err in arr:
            if err <= 1e-9:
                err_result = True
            else:
                err_result = False
            dicti = {"date_time": dateTime, "N": N, "theta": theta, "python_time": python,
                     "compiled_time": compiled, "speedup": python/compiled, "error": err, "valid": err_result}
            python_results.append(dicti)

    script_dir = Path(__file__).resolve().parent

    db_path = script_dir / "results.db"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS force_results(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date_time TEXT,
            N INTEGER,
            theta FLOAT,
            brute_time FLOAT,
            tree_time FLOAT,
            speedup FLOAT,
            error FLOAT,
            valid INTEGER
            )
            """)

        for row in results:
            cursor.execute("""
                INSERT INTO force_results(date_time, N, theta, brute_time, tree_time, speedup, error, valid)
                VALUES(:date_time, :N, :theta, :brute_time, :tree_time, :speedup, :error, :valid)
                """, row)

        cursor.execute("""
                    CREATE TABLE IF NOT EXISTS python_tree_results(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date_time TEXT,
                    N INTEGER,
                    theta FLOAT,
                    python_time FLOAT,
                    compiled_time FLOAT,
                    speedup FLOAT,
                    error FLOAT,
                    valid INTEGER
                    )
                    """)

        for row in python_results:
            cursor.execute("""
                        INSERT INTO python_tree_results(date_time, N, theta, python_time, compiled_time, speedup, error, valid)
                        VALUES(:date_time, :N, :theta, :python_time, :compiled_time, :speedup, :error, :valid)
                        """, row)
