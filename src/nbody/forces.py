from nbody.system import System
import numpy as np

G = 2.959e-4  # AU-M☉-day units
eps = 0.1  # softening parameter to avoid division by zero


# computes and returns acceleration directly instead of force
def compute_accelerations(system, G, eps):
    positions = system.positions
    masses = system.masses

    # Order of subtraction matters. You want positions[j] - positions[i]
    displacement_vector = positions[np.newaxis, :] - positions[:, np.newaxis]

    denominator = displacement_vector**2

    # denominator.sum(2) collapses the x/y/z components into a single squared
    # distance value per pair. Also the **1.5 is doing two things at once.
    # It's turning the r^2 +eps^2 directly into the softened r^3 denominator
    denominator = ((denominator.sum(2)) + eps)**1.5

    # Reshaping the (N, N) distance array so it can be broadcasted against the (N, N, 3) displacement array below
    denominator = denominator[:, :, np.newaxis]

    # reshape masses, to scale each pairs contribution by the source body's mass
    div = ((displacement_vector / denominator) *
           (masses[np.newaxis, :, np.newaxis])) * G

    # this sums each body's contributions from every other body into one total acceleration vector
    acceleration = div.sum(1)

    return acceleration
