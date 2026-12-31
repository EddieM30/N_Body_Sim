import numpy as np
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from nbody.helper_functions import build_rand_system
from nbody.forces import compute_accelerations
from nbody.barnes_hut_3d import compute_accelerations_barnes_hut_3d

if __name__ == "__main__":
    date = datetime.now(timezone.utc).isoformat()
    SEEDS = [33, 12, 65, 100]
    N = [100, 1000, 2500, 5000]
    thetas = [0.1, 0.25, 0.5, 1.0]

    results = []

    for seed in SEEDS:
        for n in N:
            system = build_rand_system(n, seed)

            brute = compute_accelerations(system, 1, 1e-20)
            for theta in thetas:
                tree = compute_accelerations_barnes_hut_3d(
                    system, 1, 1e-20, theta)

                err = np.max(np.abs(brute - tree)) / np.max(np.abs(brute))
                result = {"date_time": date, "seed": seed,
                          "n": n, "theta": theta, "err": err}
                results.append(result)
            print(f"System: {n} for SEED: {seed}")

    script_dir = Path(__file__).resolve().parent
    db_path = script_dir / "3d_results.db"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS err_results(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date_time TEXT,
            seed INTEGER,
            n INTEGER,
            theta FLOAT,
            err FLOAT)
            """)

        for row in results:
            cursor.execute("""
                INSERT INTO err_results(date_time, seed, n, theta, err)
                VALUES(:date_time, :seed, :n, :theta, :err)
                """, row)
