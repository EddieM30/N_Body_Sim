from pathlib import Path
import numpy as np

from nbody.io import load_system
from nbody.simulation import Simulation
from nbody.system import System

DATA_DIR = Path(__file__).parent / "data"

G = 2.9591220828e-4   # precise value, not the rounded one in constants.py
EPS = 1e-20           # softening effectively off
DAYS = 365            # length of every window
AU_KM = 149597870.7


def load_window(label, steps_per_day=48):
    start = load_system(DATA_DIR / f"{label}_start.json")
    end = load_system(DATA_DIR / f"{label}_end.json")
    print(label, f"({steps_per_day} steps per day)")
    print("Sun + Earth:", earth_error_km([0, 2], start, end, steps_per_day))
    print("Sun + Earth + Jupiter:",
          earth_error_km([0, 2, 3], start, end, steps_per_day))
    print("Sun + Earth + Venus:",
          earth_error_km([0, 2, 1], start, end, steps_per_day))
    print("Sun + Earth + Venus + Jupiter:",
          earth_error_km([0, 2, 3, 1], start, end, steps_per_day))
    print("Sun + Earth + Venus + Jupiter + Mercury:",
          earth_error_km([0, 2, 3, 1, 4], start, end, steps_per_day))
    print("Sun + Earth + Venus + Jupiter + Mars:",
          earth_error_km([0, 2, 3, 1, 5], start, end, steps_per_day))
    print("Sun + Earth + Venus + Jupiter + Saturn:",
          earth_error_km([0, 2, 3, 1, 6], start, end, steps_per_day))
    print("Sun + Earth + Venus + Jupiter + Uranus:",
          earth_error_km([0, 2, 3, 1, 7], start, end, steps_per_day))
    print("Sun + Earth + Venus + Jupiter + Neptune:",
          earth_error_km([0, 2, 3, 1, 8], start, end, steps_per_day))
    print("All Planets:",
          earth_error_km([0, 2, 3, 1, 4, 5, 6, 7, 8], start, end, steps_per_day))


def earth_error_km(idx, start, end, steps_per_day=48):
    # dt is in days: 48 steps per day is dt = 0.5 hours, 17,520 steps
    dt = 1 / steps_per_day
    steps = DAYS * steps_per_day

    system = System(start.positions[idx],
                    start.velocities[idx], start.masses[idx])

    sim = Simulation(system, G, EPS, dt)
    trace_array = sim.run(steps)
    sim_earth_final_pos = trace_array[-1, 1]
    sim_sun_final_pos = trace_array[-1, 0]

    sim_val = sim_earth_final_pos - sim_sun_final_pos

    real_val = end.positions[2] - end.positions[0]

    diff = np.linalg.norm(sim_val - real_val) * AU_KM
    return diff


if __name__ == "__main__":
    steps_per_day = 96
    load_window("2025-01-01", steps_per_day)
    load_window("2025-07-01", steps_per_day)
