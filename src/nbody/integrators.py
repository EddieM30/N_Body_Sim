from nbody.forces import compute_accelerations

# TODO: Update this to accept and return accelerations to be reused per function
# call cutting the number of force evaluations in half


def leap_frog_step(system, G, eps, dt, force_function=compute_accelerations):
    """KDK Leapfrog integrator.
    Advances the system forward by one timestep (dt).
    Mutates system.positions and system.velocities in place. Does not return a value.
    dt represents the size of the time step.
    G is the gravitational constant from forces.py.
    eps is a softener to prevent division by zero."""

    initial_accelerations = force_function(system, G, eps)

    # Compute velocity using current acceleration, for half timestep
    first_kick = system.velocities + (initial_accelerations * (dt / 2))

    # Update positions using the half-step velocity for a full timestep
    system.positions += (first_kick * dt)  # This is the drift step

    # Recompute accelerations at the new positions
    new_accelerations = force_function(system, G, eps)

    # Update velocity using the first kick and another half timestep
    system.velocities = first_kick + (new_accelerations * (dt / 2))
