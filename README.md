# N-Body Sim

A brute-force gravitational N-body simulator, built from scratch in Python with a leapfrog integrator, verified against real conservation laws, and running entirely client-side in the browser via Pyodide — no backend required.

![License](https://img.shields.io/badge/license-MIT-orange)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Runs in Browser](https://img.shields.io/badge/demo-runs%20in%20browser-brightgreen)

## Demo

> [!NOTE]
> Live web demo link goes here once deployed.

You can also run it locally — see [Usage](#usage) below for both the browser demo and a local matplotlib visualization.

## Features

- **Brute-force N-body gravity** — direct O(N²) pairwise force summation, vectorized with numpy broadcasting (no Python-level loops over bodies).
- **Leapfrog (velocity Verlet) integration** — a symplectic integrator, chosen specifically because it conserves energy and momentum over long integration runs, unlike explicit Euler.
- **Real astronomical data** — a full solar system scenario (Sun + 8 planets) with orbital velocities derived directly from this project's own gravitational constant, not hardcoded from an external source.
- **Zero-backend web demo** — [Pyodide](https://pyodide.org/) runs a real CPython interpreter (compiled to WebAssembly) in the browser, executing this project's actual Python physics engine client-side, with results drawn live on an HTML canvas.
- **Verified, not just tested** — energy and momentum conservation are checked empirically over hundreds of simulation steps, not just asserted.

## Physics

Each body's acceleration is computed via softened Newtonian gravity:

```
a_i = G * Σ_(j≠i) [ m_j * (r_j - r_i) / (|r_j - r_i|² + ε²)^1.5 ]
```

- **Units**: AU (distance), solar masses (mass), days (time) — chosen for numerical stability, since raw SI units (meters, kilograms, seconds) span so many orders of magnitude that floating-point precision suffers. `G = 2.959×10⁻⁴` AU³·M☉⁻¹·day⁻² in this unit system — the square of the Gaussian gravitational constant, the same value used in JPL ephemeris calculations.
- **Softening (`ε`)** avoids singularities when bodies get close, and conveniently makes self-interaction (a body's pull on itself) cancel to exactly zero without any special-casing. It comes at a real cost, though: softening technically deviates from a pure inverse-square force law, and by Bertrand's theorem, only a pure inverse-square (or harmonic oscillator) force law produces orbits that close perfectly — anything else causes gradual precession. The default `ε` is tuned for the toy test systems in this repo; realistic astronomical scenarios (like the solar system) need a much smaller override to avoid visibly distorting inner-planet orbits.
- **Leapfrog integration** advances the system with a kick-drift-kick step: a half-step velocity update, a full-step position update using that half-step velocity, a re-evaluation of acceleration at the new position, then a second half-step velocity update. This staggered structure is what makes it symplectic — energy oscillates in a small, bounded band around the true value instead of drifting monotonically the way explicit Euler does.

## Project Structure

```
N_Body_Sim/
├── src/nbody/
│   ├── system.py         # System: positions/velocities/masses as numpy arrays
│   ├── forces.py         # gravitational acceleration + potential energy
│   ├── integrators.py    # leapfrog (KDK) integrator
│   ├── simulation.py     # Simulation: step()/run() driving the integrator
│   ├── io.py              # load a scenario from JSON into a System
│   └── constants.py      # G, softening default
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

## Roadmap

Versioned by [SemVer](https://semver.org/): a bump is "minor" as long as it stays backward-compatible with everything that already calls into the physics engine, regardless of how large the change feels internally.

- **v1.1.0** — Barnes-Hut spatial tree, to move beyond O(N²) scaling for larger body counts, plus acceleration reuse between integrator steps (halving the number of force evaluations per leapfrog step). Both are drop-in changes to the existing engine, not interface changes.
- **v1.2.0** — 3D visualization via pygame, as an additional local renderer alongside the existing matplotlib script.
- **v1.3.0** — a real UI for both the web demo (scenario selection, playback controls) and the pygame renderer.

## License

MIT — see [LICENSE](LICENSE).
