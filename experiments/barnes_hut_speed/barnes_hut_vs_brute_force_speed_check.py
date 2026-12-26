import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from nbody.simulation import Simulation
from nbody.forces import compute_accelerations
from nbody.barnes_hut import compute_accelerations_barnes_hut
from nbody.system import System
from functools import partial

import time
import random


SEED = 42


def build_rand_system(N, seed):
    random.seed(seed)
    bodies = []
    velocities = []
    masses = []
    for _ in range(N):
        b = [random.uniform(1, 100), random.uniform(1, 100), 0]
        v = [0, 0, 0]
        m = random.uniform(1, 100)
        bodies.append(b)
        velocities.append(v)
        masses.append(m)

    return System(bodies, velocities, masses)


def timer(function, setup=None):
    time_list = []
    if setup is not None:
        setup()
    function()
    for _ in range(5):
        if setup is not None:
            setup()
        start = time.perf_counter()
        function()
        end = time.perf_counter()

        timing = end - start
        time_list.append(timing)
    return time_list


def reset_sim_to_original_pos_vel(sim, positions, velocities):
    pos = positions.copy()
    vel = velocities.copy()

    sim.system.positions = pos
    sim.system.velocities = vel


def run_for_n(N, thetas):
    system = build_rand_system(N, seed=SEED)

    min_brute_time = min(
        timer(lambda: compute_accelerations(system, G=1, eps=1e-20)))
    brute_acc_array = compute_accelerations(system, G=1, eps=1e-20)
    max_brute_acc = np.max(np.abs(brute_acc_array))

    barnes_timelist_per_theta = []
    err_arr = []
    for theta in thetas:
        min_barnes = min(timer(lambda: compute_accelerations_barnes_hut(
            system, G=1, eps=1e-20, theta=theta)))
        barnes_timelist_per_theta.append(min_barnes)

        tree_arr = compute_accelerations_barnes_hut(
            system, G=1, eps=1e-20, theta=theta)

        err = np.max(np.abs(brute_acc_array - tree_arr)) / max_brute_acc
        err_arr.append(err)

    return min_brute_time, zip(barnes_timelist_per_theta, thetas, err_arr)


def physics_sanity_check(N):
    system = build_rand_system(N, SEED)

    sanity_brute = compute_accelerations(system, G=1, eps=1e-20)
    sanity_tree = compute_accelerations_barnes_hut(
        system, G=1, eps=1e-20, theta=0)

    relative_err = np.max(np.abs(sanity_brute - sanity_tree)
                          ) / np.max(np.abs(sanity_brute))

    assert relative_err < 1e-9


def time_one_step_simulation(N, thetas):
    brute_system = build_rand_system(N, SEED)
    brute_system_original = [
        brute_system.positions.copy(), brute_system.velocities.copy()]
    tree_time = []

    brute_sim = Simulation(brute_system, 1, 1e-20, 0.1)
    brute_time = timer(lambda: brute_sim.run(1), partial(
        reset_sim_to_original_pos_vel, brute_sim, brute_system_original[0], brute_system_original[1]))

    tree_system = build_rand_system(N, SEED)
    tree_system_original = [
        tree_system.positions.copy(), tree_system.velocities.copy()]

    tree_time_list = []
    for theta in thetas:
        tree_sim = Simulation(tree_system, 1, 1e-20, 0.1,
                              partial(compute_accelerations_barnes_hut, theta=theta))

        tree_time = timer(lambda: tree_sim.run(1), partial(
            reset_sim_to_original_pos_vel, tree_sim, tree_system_original[0], tree_system_original[1]))
        tree_time_list.append(tree_time)

    min_tree_list = []
    for l in tree_time_list:
        min_tree_list.append(np.min(l))

    return np.min(brute_time), zip(min_tree_list, thetas)


if __name__ == "__main__":
    dateTime = datetime.now(timezone.utc).isoformat()
    Ns = [100, 1000, 2500, 5000]
    thetas = [0.25, 0.5, 1.0]
    SIM_N = 1000

    results = []
    sim_results = []

    physics_sanity_check(100)

    brute_sim_time, tree_sim_times = time_one_step_simulation(SIM_N, thetas)
    sim_results = []
    for times, theta in tree_sim_times:
        sim_dict = {"date_time": dateTime, "N": SIM_N, "theta": theta, "brute_time": brute_sim_time,
                    "tree_time": times, "speedup": brute_sim_time/times}
        sim_results.append(sim_dict)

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
                    CREATE TABLE IF NOT EXISTS step_results(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date_time TEXT,
                    N INTEGER,
                    theta FLOAT,
                    brute_time FLOAT,
                    tree_time FLOAT,
                    speedup FLOAT
                    )
                    """)

        for row in sim_results:
            cursor.execute("""
                        INSERT INTO step_results(date_time, N, theta, brute_time, tree_time, speedup)
                        VALUES(:date_time, :N, :theta, :brute_time, :tree_time, :speedup)
                        """, row)
