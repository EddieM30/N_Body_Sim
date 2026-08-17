let pyodide;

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
    setupSimulation();
}

function setupSimulation() {
    // Deliberately not indented to match the surrounding JS: these are all
    // top-level Python statements, and Python doesn't allow leading
    // whitespace on a top-level statement -- indenting this to look
    // "consistent" with the JS around it would break it with an
    // IndentationError
    pyodide.runPython(`
from nbody.io import load_system
from nbody.simulation import Simulation
from nbody.constants import G
        
system = load_system("examples/two_body.json")
sim = Simulation(system, G, 1e-6, 1)`);
}

main();
