import json
from nbody.System import System


def load_system(filepath):
    with open(filepath) as f:
        py_dict = json.load(f)

        positions = []
        velocities = []
        masses = []

        for body in py_dict["bodies"]:
            positions.append(body["position"])
            velocities.append(body["velocity"])
            masses.append(body["mass"])

        system = System(positions=positions,
                        velocities=velocities, masses=masses)

        return system
