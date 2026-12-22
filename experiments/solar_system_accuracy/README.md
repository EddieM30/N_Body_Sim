# Solar System Accuracy

## Question

How closely can this simulator match Earth's real position after one year, and how much does each added planet reduce the error?

## Hypothesis

Written before running anything.

- **Sun + Earth only:** Earth will be off by tens of thousands of km, probably under 200,000 km. My rough estimate used a = GM/r^2 and d = 1/2 at^2 for Jupiter's pull, which gave about 67,000 to 181,000 km. It likely runs high because it assumes a constant direction and ignores Jupiter's pull on the Sun.
- **Adding Jupiter:** Adding Jupiter will reduce the error by at least 75%.
- **Jupiter vs. Venus:** Jupiter will leave the simulated Earth closer to its actual position than Venus will, because Jupiter has a steadier gravitational effect on Earth than Venus does.

## Method

- Starting positions and velocities come from NASA JPL Horizons. I compare the final state with Horizons one year later.
- I use the Earth-Moon barycenter instead of Earth, measured relative to the Sun.
- Five runs: Sun + Earth; + Jupiter; Sun + Earth + Venus; Sun + Earth + Jupiter + Venus; all planets.
- Every run uses the same start date, timestep, integrator (KDK leapfrog), and length.
- Softening is effectively off (eps = 1e-20), and G is at full precision (2.9591220828e-4), not the rounded value in `constants.py`.
- Units are AU, solar masses, and days.
- dt = 0.5 hours, 17,520 steps, chosen to keep integrator error under 100 km.
- Two one-year windows, with the five runs repeated in each:
  - Jan 1, 2025 to Jan 1, 2026, which includes a close Venus pass in March 2025.
  - July 1, 2025 to July 1, 2026, which has no close Venus pass, since the next one isn't until October 2026.

## Validation

`tests/test_circular_orbit.py` puts a near-massless body on a circular orbit at 1 AU with v = sqrt(G), so the period is 2π/sqrt(G) from Kepler's third law. It runs exactly one orbit and measures how far the body ends up from where it started.

| Steps per orbit | Error after one orbit (AU) |
|-----------------|----------------------------|
| 1000            | 8.268e-05                  |
| 2000            | 2.067e-05                  |
| 4000            | 5.168e-06                  |

The error drops by about 4x each time I double the steps, which confirms second-order accuracy.

## Limitations

Newtonian gravity only, no moons or asteroids.

## Results

Not run yet.
