# N-Body Sim

A gravitational N-body simulator, built from scratch in Python with a leapfrog integrator and a choice of brute-force or Barnes-Hut force calculation (including a compiled, parallel 3D octree), verified against real conservation laws, with a demo that runs entirely client-side in the browser via Pyodide — no backend required.

![License](https://img.shields.io/badge/license-MIT-orange)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Runs in Browser](https://img.shields.io/badge/demo-runs%20in%20browser-brightgreen)

## Demo

> [!NOTE]
> Live web demo link goes here once deployed.

You can also run it locally — see [Usage](#usage) below for both the browser demo and a local matplotlib visualization. The browser demo is currently a bare canvas that animates the solar system with the brute-force calculation; it has no controls yet.

## Features

- **Brute-force N-body gravity** — direct O(N²) pairwise force summation, vectorized with numpy broadcasting (no Python-level loops over bodies).
- **Barnes-Hut quadtree (2D)** — an optional force calculation that replaces a distant group of bodies with a single body at their center of mass, controlled by an opening angle `theta` (smaller is more accurate and slower). It plugs into `Simulation` through its `force_function` argument. This first version is pure Python and 2D only, and on the author's laptop it beats the vectorized brute-force code only above a crossover N that depends on `theta` — see the [speed experiment](experiments/barnes_hut_speed/README.md).
- **Barnes-Hut octree (3D), compiled** — the same approximation in three dimensions, stored in flat arrays, compiled with [numba](https://numba.pydata.org/), with the force queries run in parallel. At N = 5,000 and `theta` = 1.0 it measured 68.7x faster than brute force with a 2.0% error on the author's laptop ([speed experiment](experiments/compiled_barnes_hut/README.md); measured before the tree build was also compiled). A pure-Python 3D version is kept as the readable reference.
- **Leapfrog (velocity Verlet) integration** — a symplectic integrator, chosen specifically because it conserves energy and momentum over long integration runs, unlike explicit Euler. Each step reuses the previous step's accelerations, so a run makes one force evaluation per step.
- **Real astronomical data** — a full solar system scenario (Sun + 8 planets) with orbital velocities derived directly from this project's own gravitational constant, not hardcoded from an external source.
- **Zero-backend web demo** — [Pyodide](https://pyodide.org/) runs a real CPython interpreter (compiled to WebAssembly) in the browser, executing this project's actual Python physics engine client-side, with results drawn live on an HTML canvas.
- **Verified, not just tested** — energy and momentum conservation are checked empirically over hundreds of simulation steps, not just asserted.
- **Experiments with predictions written first** — the [solar system accuracy experiment](experiments/solar_system_accuracy/README.md) compares a year of simulated planets against JPL Horizons data (Earth ends up 73 to 102 km from the Horizons position for the two start dates tested), and the [Barnes-Hut speed experiment](experiments/barnes_hut_speed/README.md) and [compiled speed experiment](experiments/compiled_barnes_hut/README.md) measure where each tree beats brute force. Those three READMEs record the predictions before the results; the [3D accuracy experiment](experiments/3d_tree_acc/README.md) made none, and only measures the octree's error.

## Physics

Each body's acceleration is computed via softened Newtonian gravity:

```
a_i = G * Σ_(j≠i) [ m_j * (r_j - r_i) / (|r_j - r_i|² + ε²)^1.5 ]
```

- **Units**: AU (distance), solar masses (mass), days (time) — chosen for numerical stability, since raw SI units (meters, kilograms, seconds) span so many orders of magnitude that floating-point precision suffers. `G = 2.959×10⁻⁴` AU³·M☉⁻¹·day⁻² in this unit system — the square of the Gaussian gravitational constant, the same value used in JPL ephemeris calculations.
- **Softening (`ε`)** avoids singularities when bodies get close, and conveniently makes self-interaction (a body's pull on itself) cancel to exactly zero without any special-casing. It comes at a real cost, though: softening technically deviates from a pure inverse-square force law, and by Bertrand's theorem, only a pure inverse-square (or harmonic oscillator) force law produces orbits that close perfectly — anything else causes gradual precession. The default `ε` is tuned for the toy test systems in this repo; realistic astronomical scenarios (like the solar system) need a much smaller override to avoid visibly distorting inner-planet orbits.
- **Leapfrog integration** advances the system with a kick-drift-kick step: a half-step velocity update, a full-step position update using that half-step velocity, a re-evaluation of acceleration at the new position, then a second half-step velocity update. This staggered structure is what makes it symplectic — energy oscillates in a small, bounded band around the true value instead of drifting monotonically the way explicit Euler does.

- **Barnes-Hut approximation** groups bodies in a tree: a quadtree in 2D, an octree in 3D. When computing the force on a body, a tree node is treated as one body at its center of mass if the node's width is less than `theta` times the distance from the body to that center of mass, and a node that contains the body itself is never approximated. At `theta = 0` nothing is approximated and the result matches brute force to rounding. Larger `theta` is faster and less accurate. The quadtree ignores z and leaves the z acceleration at zero, so use an octree for systems that are not planar, such as the solar system scenario.

## Project Structure

```
N_Body_Sim/
├── src/nbody/
│   ├── system.py         # System: positions/velocities/masses as numpy arrays
│   ├── forces.py         # gravitational acceleration + potential energy
│   ├── barnes_hut.py     # 2D quadtree (QuadNode) and tree-based accelerations
│   ├── barnes_hut_3d.py  # 3D octree (OctNode), pure Python
│   ├── barnes_hut_3d_numba.py  # flat-array 3D octree, compiled with numba
│   ├── helper_functions.py     # random test systems and timing helpers
│   ├── integrators.py    # leapfrog (KDK) integrator
│   ├── simulation.py     # Simulation: step()/run() driving the integrator
│   ├── io.py              # load a scenario from JSON into a System
│   └── constants.py      # G, softening default
├── experiments/           # measured experiments, each with predictions, method and results
├── web/                   # Pyodide-powered browser demo (static, no backend)
├── scripts/run_local.py  # matplotlib visualization for local dev/debugging
├── examples/               # scenario JSON files (two-body, solar system)
└── tests/                  # pytest suite, including conservation-law checks
```

## Installation

Requires Python 3.12+.

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
pip install -e .
```

The editable install (`pip install -e .`) makes the `nbody` package importable from anywhere in the environment, regardless of your current working directory.

## Usage

**Run the test suite:**
```bash
pytest
```

**Visualize a scenario locally** (matplotlib, static trajectory plot):
```bash
python scripts/run_local.py
```

**Use a Barnes-Hut tree instead of brute force:** pass it to `Simulation` as the force function, with `theta` fixed using `functools.partial`:
```python
from functools import partial
from nbody.barnes_hut_3d_numba import compute_accelerations_barnes_hut_3d_flat
from nbody.simulation import Simulation

sim = Simulation(system, G, eps, dt,
                 force_function=partial(compute_accelerations_barnes_hut_3d_flat, theta=0.5))
```
This is the compiled 3D octree. The first call compiles it, which takes a few seconds. It overtook brute force at about N = 35 to 40 in the [compiled speed experiment](experiments/compiled_barnes_hut/README.md), so brute force is still the better choice for the small scenarios in `examples/`. At `theta` = 1.0 the error can exceed 5% on some systems; 0.5 stayed well under it in both 3D experiments.

The pure-Python trees take the same arguments: `compute_accelerations_barnes_hut_3d` (3D) and `compute_accelerations_barnes_hut` (2D, planar systems only).

**Run the browser demo locally:**
```bash
python -m http.server
```
Then open `http://localhost:8000/web/index.html` in a browser. A local server is required — opening `index.html` directly (`file://`) will block the requests Pyodide needs to load the physics engine.

## Testing

> [!TIP]
> `tests/test_integrators.py` is the most interesting file in this repo if you want to see the physics actually get verified, not just exercised.

Beyond standard unit tests (shape validation, known-value regression checks, edge cases like a single isolated body or coincident positions), this project specifically tests:

- **Energy conservation** over 100 leapfrog steps, within a tolerance chosen from the integrator's actual observed error — this is what confirms leapfrog is behaving symplectically, not just running without crashing.
- **Momentum conservation** to near machine precision, on a deliberately messy 5-body system with full 3D motion — this holds regardless of integrator choice, since it follows directly from Newton's third law being exactly satisfied in the force calculation.
- **Newton's third law** directly, via mass-weighted acceleration between two bodies.

For the Barnes-Hut tree, the tests check:

- A hand-calculated acceleration for a 3-4-5 triangle of bodies.
- That the tree matches brute force exactly at `theta = 0`, including inside a full `Simulation` run.
- That the error grows as `theta` grows.
- That a body sitting exactly at a node's center of mass causes no division by zero, and that a node containing the body being computed is never approximated.
- That insertion stops at a maximum depth instead of recursing forever when bodies coincide.
- That the 3D octree matches brute force at `theta = 0` and matches the quadtree on flat systems.
- That the compiled octree matches the pure-Python octree and hand calculations, handles identical positions and a lone body, and raises an error if it cannot fit the tree.

## Roadmap

Versioned by [SemVer](https://semver.org/): a bump is "minor" as long as it stays backward-compatible with everything that already calls into the physics engine, regardless of how large the change feels internally.

- **v1.1.0** — Barnes-Hut spatial tree, to move beyond O(N²) scaling for larger body counts, plus acceleration reuse between integrator steps (halving the number of force evaluations per leapfrog step). Both are drop-in changes to the existing engine, not interface changes. Status: done — the 2D quadtree, the 3D octree (pure Python and compiled) and acceleration reuse are all on `master`.
- **v1.2.0** — 3D visualization via pygame, as an additional local renderer alongside the existing matplotlib script.
- **v1.3.0** — a real UI for both the web demo (scenario selection, playback controls) and the pygame renderer.

## License

MIT — see [LICENSE](LICENSE).

## AI assistance

Claude (Anthropic's AI assistant, used through Claude Code) helped with this project. This is a learning project, and in the work through the 2D tree the author wrote most of the code, including the 2D Barnes-Hut tree, the `force_function` hook, the benchmark script, and the predictions in each experiment README, which were written before any results existed. The list below covers the work recorded in this repository's history from commit `72c4420` onward; I (Claude) have no record of how the earlier commits were made, so this note does not cover them.

Claude's contributions:

- **Code review and explanation.** Read the author's code and tests, found bugs (for example the inverted "inside the node" check, the division by zero when a body sits at a node's center of mass, and state not being reset between timed repeats in the benchmark), and explained concepts the author had not yet met in class, such as `functools.partial`, lambdas and NumPy.
- **Tests and fixes on request.** Wrote some tests and small fixes when asked, including the center-of-mass division-by-zero test and its fix check.
- **Solar system accuracy experiment.** Drafted the README structure, helped with the JPL Horizons fetch and run scripts (body IDs, a steps-per-day parameter, the all-planets run), ran the experiments, and recorded the results next to the author's predictions.
- **Barnes-Hut speed experiment.** Reviewed the benchmark design and the SQLite storage, queried the results database, drafted the Results section of its README, and wrote this README update and the `leap_frog_step` docstring.
- **3D octree and compiled version.** Co-authored the commits for the pure-Python octree, the flat-array numba version, their tests, and the 3D accuracy and compiled speed experiments.
- **Integrator and build speedups.** Co-authored acceleration reuse between steps, the compiled build loop, their test and the README updates.
- **Git housekeeping.** Branch and merge cleanup, cherry-picks, and commit messages.

Every commit Claude contributed to carries a `Co-Authored-By` trailer. List them with `git log --grep="Co-Authored-By"`.
