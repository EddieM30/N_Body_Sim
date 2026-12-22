from pathlib import Path
import numpy as np

from nbody.io import load_system
from nbody.simulation import Simulation
from nbody.system import System

DATA_DIR = Path(__file__).parent / "data"

G = 2.9591220828e-4   # precise value, not the rounded one in constants.py
EPS = 1e-20           # softening effectively off
DT = 1 / 48           # half an hour, in days
STEPS = 365 * 48      # 17,520
AU_KM = 149597870.7

start = load_system(DATA_DIR / "2025-01-01_start.json")
end = load_system(DATA_DIR / "2025-01-01_end.json")


def earth_error_km(idx):
    system = System(start.positions[idx],
                    start.velocities[idx], start.masses[idx])

    sim = Simulation(system, G, EPS, DT)
    trace_array = sim.run(STEPS)
    sim_earth_final_pos = trace_array[-1, 1]
    sim_sun_final_pos = trace_array[-1, 0]

    sim_val = sim_earth_final_pos - sim_sun_final_pos

    real_val = end.positions[2] - end.positions[0]

    diff = np.linalg.norm(sim_val - real_val) * AU_KM
    return diff


if __name__ == "__main__":
    print("Sun + Earth:", earth_error_km([0, 2]))
    print("Sun + Earth + Jupiter:", earth_error_km([0, 2, 3]))
    print("Sun + Earth + Venus:", earth_error_km([0, 2, 1]))
    print("Sun + Earth + Venus + Jupiter:", earth_error_km([0, 2, 3, 1]))
