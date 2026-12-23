import json
from pathlib import Path
from astroquery.jplhorizons import Horizons

GM_SUN = 132712440041.279


# Order matters: run_experiment.py picks bodies by position. Keep the first
# four as Sun, Venus, Earth_Moon, Jupiter and append anything new after them.
BODIES = {
    "Sun": {"id": "10", "mass": 1.0},
    "Venus": {"id": "2", "mass": 324858.592 / GM_SUN},
    "Earth_Moon": {"id": "3", "mass": (398600.435507 + 4902.800118) / GM_SUN},
    "Jupiter": {"id": "5", "mass": 126712764.1 / GM_SUN},
    "Mercury": {"id": "1", "mass": 22031.868551 / GM_SUN},
    "Mars": {"id": "4", "mass": 42828.375816 / GM_SUN},
    "Saturn": {"id": "6", "mass": 37940584.841800 / GM_SUN},
    "Uranus": {"id": "7", "mass": 5794556.400000 / GM_SUN},
    "Neptune": {"id": "8", "mass": 6836527.100580 / GM_SUN}
}


def fetch_and_save_Horizons(start_date, label):

    start_bodies = []
    end_bodies = []

    for name, info in BODIES.items():
        table = Horizons(id=info['id'], location="@0",
                         epochs=[start_date, start_date + 365]).vectors()
        start_pos = {
            "name": name,
            "position": [float(table["x"][0]), float(table["y"][0]), float(table["z"][0])],
            # same idea with vx, vy, vz
            "velocity": [float(table["vx"][0]), float(table["vy"][0]), float(table["vz"][0])],
            "mass": info["mass"],
        }

        end_pos = {
            "name": name,
            "position": [float(table["x"][1]), float(table["y"][1]), float(table["z"][1])],
            # same idea with vx, vy, vz
            "velocity": [float(table["vx"][1]), float(table["vy"][1]), float(table["vz"][1])],
            "mass": info["mass"],
        }

        start_bodies.append(start_pos)
        end_bodies.append(end_pos)

    DATA_DIR = Path(__file__).parent / "data"
    DATA_DIR.mkdir(exist_ok=True)

    with open(DATA_DIR / f"{label}_start.json", "w") as f:
        json.dump({"name": f"Start, {label}",
                   "bodies": start_bodies}, f, indent=4)

    with open(DATA_DIR / f"{label}_end.json", "w") as f:
        json.dump({"name": f"End, {label}",
                   "bodies": end_bodies}, f, indent=4)


if __name__ == "__main__":
    fetch_and_save_Horizons(2460676.5, "2025-01-01")
    fetch_and_save_Horizons(2460857.5, "2025-07-01")
