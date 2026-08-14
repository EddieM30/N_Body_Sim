from nbody.system import System
import numpy as np

G = 2.959e-4  # AU-M☉-day units
eps = 0.1  # softening parameter to avoid division by zero


def compute_accelerations(system, G, eps):
    positions = system.positions
    masses = system.masses

    displacement_vector = positions[np.newaxis, :] - positions[:, np.newaxis]

    denominator = displacement_vector**2
    denominator = ((denominator.sum(2)) + eps)**1.5
    denominator = denominator[:, :, np.newaxis]

    div = ((displacement_vector / denominator) *
           (masses[np.newaxis, :, np.newaxis])) * G

    acceleration = div.sum(1)

    return acceleration
