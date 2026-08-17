import matplotlib.pyplot as plt
from nbody.constants import G
from nbody.io import load_system
from nbody.simulation import Simulation

dt = 1
steps = 2000

solar_system = load_system("examples/solar_system.json")
sim = Simulation(solar_system, G, 1e-6, dt)
trace = sim.run(steps)

for i in range(trace.shape[1]):
    plt.plot(trace[:, i, 0], trace[:, i, 1])

plt.xlabel("AU")
plt.ylabel("AU")
plt.title("Solar System")
plt.gca().set_aspect('equal')
plt.show()
