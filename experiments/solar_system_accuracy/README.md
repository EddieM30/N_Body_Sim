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

Two windows: Jan 1, 2025 to Jan 1, 2026, and July 1, 2025 to July 1, 2026. Error is the distance between the simulated and the Horizons Earth-Moon barycenter, measured relative to the Sun, after 17,520 steps. The all-planets run is at the end of this section.

### Jan 1, 2025 to Jan 1, 2026

| Bodies                       | Error (km) | Error removed vs. Sun + Earth |
|------------------------------|-----------:|------------------------------:|
| Sun + Earth                  |     30,990 |                             - |
| Sun + Earth + Jupiter        |     24,335 |                           21% |
| Sun + Earth + Venus          |      7,284 |                           76% |
| Sun + Earth + Venus + Jupiter|        523 |                           98% |

Both of my predictions were wrong. Jupiter removed about 21% of the error, not at least 75%, and Venus left the simulated Earth closer than Jupiter did, not the other way around. The Sun + Earth error of about 31,000 km is inside my predicted range.

Possible reasons, not tested yet:
- Jupiter pulls the Sun as well as Earth, so much of its effect cancels when Earth is measured relative to the Sun.
- Venus had a close pass in March 2025, inside this window. The July window has no close pass, so Venus should remove much less of the error there if this is the reason. July does not support this in percentages: Venus removed more there (86% vs 76%), not less. In km it removed less (about 17,100 km in July vs 23,700 km in January), which fits the idea. But the Sun + Earth error also shrank by about 11,200 km, so the km drop could be a smaller error to remove and not a weaker Venus. The two windows start from different errors, so I can't tell these apart yet. Not proven either way.

Prediction for the July window (July 1, 2025 to July 1, 2026), written before fetching that data:

- Sun + Earth: within 10% of the Jan error (30,990 km), since I trust the integrator.
- + Jupiter: about a 32% cut. Its pull stays the same, but it looks about 50% stronger because Venus matters less.
- + Venus: about a 65% cut. There is no close flyby of Earth, so its effect drops by as much as Jupiter's rises.
- + both: a 98% cut, within 5 points. The two changes balance out.
- Venus will still have a bigger effect than Jupiter overall, because it is so much closer to Earth.

### July 1, 2025 to July 1, 2026

| Bodies                       | Error (km) | Error removed vs. Sun + Earth |
|------------------------------|-----------:|------------------------------:|
| Sun + Earth                  |     19,771 |                             - |
| Sun + Earth + Jupiter        |     16,371 |                           17% |
| Sun + Earth + Venus          |      2,713 |                           86% |
| Sun + Earth + Venus + Jupiter|        751 |                           96% |

### July predictions vs. results

| Prediction                          | Result                                 | Held? |
|-------------------------------------|----------------------------------------|-------|
| Sun + Earth within 10% of 30,990 km | 19,771 km, 36% lower                   | No    |
| + Jupiter: about a 32% cut          | 17% cut                                | No    |
| + Venus: about a 65% cut            | 86% cut                                | No    |
| + both: 98% cut, within 5 points    | 96% cut                                | Yes   |
| Venus beats Jupiter                 | Yes, by a lot (86% vs 17%)             | Yes   |

### Timestep check: prediction

Written before running it. I will rerun the July window at 24, 48 and 96 steps per day (dt = 1 hour, 0.5 hours and 0.25 hours), for Sun + Earth and for Sun + Earth + Venus + Jupiter, to see how much of the error is the integrator and how much is missing planets.

My estimate of the integrator error in the current runs is about 40 km. I got it from the circular orbit test, which has no missing planets, so its error is all timestep:

1. The error at 4,000 steps is 5.168e-06 AU, which is about 773 km (times 149,597,870.7 km per AU).
2. My runs use 17,520 steps, which is 4.38 times as many. The error falls with the square of the steps, so I divide by about 19.2.
3. 773 / 19.2 is about 40 km.

This is rough, since Earth's real orbit is not a perfect circle. Halving the timestep cuts the 40 km by 4, to about 10 km, so the result should move by about 30 km at most, up or down. The timestep error and the missing-planet error can point in different directions, so I give a range on both sides of the current number:

- Sun + Earth at 96 steps per day: 19,741 to 19,801 km (now 19,771 km).
- Sun + Earth + Venus + Jupiter at 96 steps per day: 721 to 781 km (now 751 km).

Reason: I think the missing planets matter much more than the timestep error, so adding planets should shrink the error far more than changing the timestep does.

### Timestep check: results

Error in km after one year, at 24, 48 and 96 steps per day (dt = 1 hour, 0.5 hours, 0.25 hours). The last column is the change from 48 to 96 steps per day.

Jan 1, 2025 to Jan 1, 2026:

| Bodies                        |     24 |     48 |     96 | 48 to 96 |
|-------------------------------|-------:|-------:|-------:|---------:|
| Sun + Earth                   | 31,114 | 30,990 | 30,959 |      -31 |
| Sun + Earth + Jupiter         | 24,458 | 24,335 | 24,305 |      -31 |
| Sun + Earth + Venus           |  7,408 |  7,284 |  7,253 |      -31 |
| Sun + Earth + Venus + Jupiter |    647 |    523 |    492 |      -31 |

July 1, 2025 to July 1, 2026:

| Bodies                        |     24 |     48 |     96 | 48 to 96 |
|-------------------------------|-------:|-------:|-------:|---------:|
| Sun + Earth                   | 19,888 | 19,771 | 19,741 |      -29 |
| Sun + Earth + Jupiter         | 16,489 | 16,371 | 16,342 |      -29 |
| Sun + Earth + Venus           |  2,828 |  2,713 |  2,684 |      -29 |
| Sun + Earth + Venus + Jupiter |    633 |    751 |    780 |      +29 |

My prediction vs. what happened, for July at 96 steps per day:

| Setup                         | My range (km)    | Result (km) | Held? |
|-------------------------------|------------------|------------:|-------|
| Sun + Earth                   | 19,741 to 19,801 |    19,741.2 | Yes, at the bottom edge |
| Sun + Earth + Venus + Jupiter | 721 to 781       |       780.3 | Yes, at the top edge    |

Both held, but only just, because the shift was about 29 km, almost exactly the 30 km maximum I predicted.

What the runs show:
- If the integrator error scales with dt squared, the 24 to 48 change should be 3 times the error at 48 steps per day, and the 48 to 96 change should be 3/4 of it. The 24 to 48 changes (about 118 to 125 km) give 39 to 41 km, and the 48 to 96 changes (about 29 to 31 km) give 39 to 41 km. Both match my 40 km estimate.
- The change is almost the same size in every run in a window, whatever planets are in it. So it is mostly one timestep error in Earth's orbit. Whether it adds to or subtracts from the total depends on which way the missing-planet error points. That is why the July four-body error went up as the timestep got smaller.
- At 96 steps per day the timestep error should be about 10 km, so these numbers are close to converged.
- The four-body error depends on dt by about 30 km, so any single number I quote should say which dt it used. At 96 steps per day it is about 490 km in January and 780 km in July, with the Venus and Jupiter percentages barely changed.

### All-planets run: prediction

Written before fetching the extra planets. "All planets" means the Sun plus Mercury through Neptune; I left Pluto out. All numbers are at 48 steps per day, so they compare with the 523 km (January) and 751 km (July) four-body errors. The lower end of each range is my 40 km integrator error estimate.

- January, all planets: between 40 and 75 km (now 523 km). I'm that confident the missing planets explain what is left over.
- July, all planets: between 40 and 100 km (now 751 km).
- Of the new planets, Mars will matter more than Saturn, because of distance. Just like Venus mattered more than Jupiter, Mars will matter more than Saturn, since Saturn is even farther away and the 1/r^2 falloff is important.
- Mercury: adding it alone to the four-body run will change the error by less than 30 km.

### All-planets run: results

All at 48 steps per day. "Change" is the change from the four-body error (Sun + Earth + Venus + Jupiter) when that planet is added alone.

Jan 1, 2025 to Jan 1, 2026:

| Bodies                              | Error (km) | Change (km) |
|-------------------------------------|-----------:|------------:|
| Sun + Earth + Venus + Jupiter       |        523 |           - |
| + Mercury                           |        206 |        -317 |
| + Mars                              |        375 |        -148 |
| + Saturn                            |      1,277 |        +754 |
| + Uranus                            |        529 |          +6 |
| + Neptune                           |        528 |          +5 |
| All planets (Mercury to Neptune)    |         73 |        -450 |

July 1, 2025 to July 1, 2026:

| Bodies                              | Error (km) | Change (km) |
|-------------------------------------|-----------:|------------:|
| Sun + Earth + Venus + Jupiter       |        751 |           - |
| + Mercury                           |      1,464 |        +713 |
| + Mars                              |        166 |        -585 |
| + Saturn                            |        222 |        -529 |
| + Uranus                            |        747 |          -4 |
| + Neptune                           |        745 |          -6 |
| All planets (Mercury to Neptune)    |        102 |        -649 |

My prediction vs. what happened:

| Prediction                              | Result                              | Held?                 |
|-----------------------------------------|-------------------------------------|-----------------------|
| January all planets, 40 to 75 km        | 73 km                               | Yes                   |
| July all planets, 40 to 100 km          | 102 km                              | No, missed by about 2 km |
| Mercury alone changes it by under 30 km | 317 km (Jan) and 713 km (July)      | No                    |
| Mars matters more than Saturn           | Mars -148 and Saturn +754 (Jan); Mars -585 and Saturn -529 (July) | Still open |

Why Mars against Saturn is still open: the change in error doesn't show how much a planet matters, because the effects of the missing planets partly cancel. Adding one planet alone can push the error up or down depending on which way the others were pulling. That is how adding Mercury could help in January and hurt in July, and how Saturn alone could make January worse. So I can't settle Mars against Saturn from these numbers.

### Still open

- Measure how far each planet moves Earth, with and without it, to settle Mars against Saturn.
- Find out what is left in the 73 and 102 km beyond the roughly 40 km of timestep error.
- Test the close-pass explanation for Venus by comparing Earth with and without it, day by day.
- Test the explanation that Jupiter pulls the Sun as well as Earth.
- Try an 8-year window, so it covers the full Venus pattern.
