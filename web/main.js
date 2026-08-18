let pyodide;
const simCanvas = document.getElementById("simCanvas");
const ctx = simCanvas.getContext("2d");
const centerX = simCanvas.width / 2;
const centerY = simCanvas.height / 2;
let scale;


async function main() {

    pyodide = await loadPyodide();
    console.log("Pyodide loaded: ", pyodide)
    await pyodide.loadPackage("numpy");
    console.log("numpy loaded")

    // Pyodide's virtual filesystem starts completely empty and won't
    // auto-create parent directories, so both need to exist before any
    // file gets written into them below
    pyodide.FS.mkdir("nbody");
    pyodide.FS.mkdir("examples");

    let fileArray = ["__init__.py", "system.py", "forces.py", "integrators.py", "constants.py", "simulation.py", "io.py"];
    let scenarios = ["two_body.json", "solar_system.json"];

    // Pyodide can't see this project's local files on its own -- each one
    // has to be fetched over HTTP and written into the virtual filesystem
    // by hand, mirroring the real project's folder structure so that
    // `import nbody` and `load_system("examples/...")` work the same way
    // inside the browser as they do locally
    for (const file of fileArray) {
        try {
            const response = await fetch(`../src/nbody/${file}`);

            if (!response.ok) {
                throw new Error(`Could not fetch: ${file}`);
            }

            const data = await response.text();

            pyodide.FS.writeFile(`nbody/${file}`, data);

        } catch (error) {
            console.error('Fetch failed: ', error);
        }
    }

    for (const file of scenarios) {
        try {
            const response = await fetch(`../examples/${file}`);

            if (!response.ok) {
                throw new Error(`Could not fetch: ${file}`);
            }

            const data = await response.text();

            pyodide.FS.writeFile(`examples/${file}`, data);

        } catch (error) {
            console.error('Fetch failed: ', error);
        }
    }

    // Called from here, inside main(), rather than after it -- main() is
    // async, so calling setupSimulation() separately after main() (instead
    // of awaiting it first) would race ahead before pyodide was assigned
    const maxDistance = setupSimulation();
    scale = Math.min(simCanvas.width, simCanvas.height) / 2 / (maxDistance * 1.2);
    animate();
}

function setupSimulation() {
    // Deliberately not indented to match the surrounding JS: these are all
    // top-level Python statements, and Python doesn't allow leading
    // whitespace on a top-level statement -- indenting this to look
    // "consistent" with the JS around it would break it with an
    // IndentationError

    // maxDistance is used to determine the scale of the system to ensure that
    // that the positions of the bodies do not fall of the screen.
    let maxDistance = pyodide.runPython(`
import numpy as np
from nbody.io import load_system
from nbody.simulation import Simulation
from nbody.constants import G
        
system = load_system("examples/solar_system.json")
sim = Simulation(system, G, 1e-6, 1)

max_distance = max((x**2 + y**2)**.5 for x, y in system.positions[:, :2])
max_distance`);
    return maxDistance;
}

function animate() {
    // calling sim.step() before fetching positions so what gets drawn reflects
    // the new state and not the last frame's
    pyodide.runPython("sim.step()");

    // Python garbage collection cannot get rid of something that JS is still
    // holding onto. To not use .destroy() would create a memory leak since this
    // function is potentially running 60x/second
    let positionsProxy = pyodide.runPython("sim.system.positions");
    let positions = positionsProxy.toJs();
    positionsProxy.destroy();
    ctx.clearRect(0, 0, simCanvas.width, simCanvas.height);


    for (const [x, y] of positions) {
        const pixelX = centerX + x * scale;

        // We use centerY - y to because canvas uses an inverted y-coordinate plane
        const pixelY = centerY - y * scale;
        ctx.beginPath();
        ctx.arc(pixelX, pixelY, 1, 0, 2 * Math.PI);
        ctx.fill();
    }

    // This is what creates the loop, rescheduling the animate() function itself until terminated.
    requestAnimationFrame(animate);

}

main();
