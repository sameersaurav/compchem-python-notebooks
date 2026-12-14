# %% [markdown]
# # Experiment 5: A box of liquid water
#
# **Aim.** Run a molecular dynamics (MD) simulation of about 500 water molecules, and calculate two properties of the liquid: its structure (the radial distribution function) and how fast its molecules move (the self-diffusion coefficient).
#
# **Syllabus link.** States of matter: structure of liquids, hydrogen bonding. Transport properties: diffusion, Einstein's relation. Statistical thermodynamics: temperature and molecular motion.
#
# **What you will do.**
# 1. Fill a cubic box with water molecules described by a classical model (TIP3P).
# 2. Solve Newton's equations of motion in steps of 2 femtoseconds, at 298 K, for about 100 picoseconds.
# 3. From the saved snapshots, calculate the O–O radial distribution function $g(r)$ and the mean squared displacement of the molecules.
#
# **Note.** The simulation is the slowest step; you can shorten it by reducing `PRODUCTION_PS`.

# %% [markdown]
# ## 0. Setup
# Run the next cell first. In Google Colab it installs OpenMM and MDTraj.

# %%
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openmm", "mdtraj"], check=True)

# %%
import numpy as np
import matplotlib.pyplot as plt
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import mdtraj as md

TEMPERATURE = 298.15 * unit.kelvin
TIMESTEP = 2.0 * unit.femtoseconds
EQUILIBRATION_PS = 30
PRODUCTION_PS = 100
SAVE_EVERY_PS = 0.2

# %% [markdown]
# ## 1. Build the box
# OpenMM fills a cubic box, 2.5 nm on each side, with water molecules. *Periodic boundary conditions* make the box repeat in every direction, so a molecule leaving one face re-enters through the opposite face, and there are no walls.

# %%
forcefield = app.ForceField("tip3p.xml")
modeller = app.Modeller(app.Topology(), [])
modeller.addSolvent(forcefield, model="tip3p", boxSize=mm.Vec3(2.5, 2.5, 2.5) * unit.nanometer)
n_water = modeller.topology.getNumResidues()
print(f"{n_water} water molecules")

def make_system(pressure=None):
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME,
                                     nonbondedCutoff=0.9 * unit.nanometer, rigidWater=True)
    if pressure is not None:
        system.addForce(mm.MonteCarloBarostat(pressure, TEMPERATURE))
    return system

def density(box_nm):
    return n_water * 18.015 / 6.02214e23 / (box_nm * 1e-7) ** 3      # g/cm^3

# %% [markdown]
# ## 2. Run the simulation
# **Equilibration.** The packing from step 1 is only approximate, so we first let the box size adjust at a pressure of 1 bar (a *barostat*) until the density settles. We use a Langevin thermostat here, which brings the system to 298 K quickly.
#
# **Production.** We then fix the box at its equilibrated size and switch to a Nosé–Hoover thermostat, which keeps the temperature at 298 K while disturbing the natural motion of the molecules very little. Only these snapshots are analysed.

# %%
steps_per_ps = int(1.0 / TIMESTEP.value_in_unit(unit.picoseconds))
platform = mm.Platform.getPlatformByName("CPU")

eq = app.Simulation(modeller.topology, make_system(pressure=1.0 * unit.bar),
                    mm.LangevinMiddleIntegrator(TEMPERATURE, 1.0 / unit.picosecond, TIMESTEP), platform)
eq.context.setPositions(modeller.positions)
eq.minimizeEnergy()
eq.context.setVelocitiesToTemperature(TEMPERATURE)
densities = []
for i in range(EQUILIBRATION_PS):
    eq.step(steps_per_ps)
    L = eq.context.getState().getPeriodicBoxVectors()[0][0].value_in_unit(unit.nanometer)
    densities.append(density(L))
state = eq.context.getState(getPositions=True, getVelocities=True)
box = state.getPeriodicBoxVectors()[0][0].value_in_unit(unit.nanometer)
print(f"Equilibration ({EQUILIBRATION_PS} ps) finished")
print(f"Density over the last 10 ps: {np.mean(densities[-10:]):.3f} g/cm3 (experiment at 298 K: 0.997)")

system = make_system()
simulation = app.Simulation(modeller.topology, system,
                            mm.NoseHooverIntegrator(TEMPERATURE, 1.0 / unit.picosecond, TIMESTEP), platform)
simulation.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
simulation.context.setPositions(state.getPositions())
simulation.context.setVelocities(state.getVelocities())

save_steps = int(SAVE_EVERY_PS * steps_per_ps)
n_frames = int(PRODUCTION_PS / SAVE_EVERY_PS)
frames, temperatures = [], []
n_dof = system.getNumParticles() * 3 - system.getNumConstraints() - 3
for i in range(n_frames):
    simulation.step(save_steps)
    st = simulation.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
    frames.append(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    ke = st.getKineticEnergy()
    temperatures.append((2 * ke / (n_dof * unit.MOLAR_GAS_CONSTANT_R)).value_in_unit(unit.kelvin))
print(f"Production ({PRODUCTION_PS} ps, {n_frames} snapshots) finished")
print(f"Average temperature: {np.mean(temperatures):.1f} K")

# %% [markdown]
# ## 3. Structure: the radial distribution function
# $g(r)$ tells us how likely we are to find another oxygen at distance $r$ from a given oxygen, compared with a completely random arrangement. Peaks show shells of neighbours.

# %%
traj = md.Trajectory(np.array(frames), md.Topology.from_openmm(modeller.topology),
                     unitcell_lengths=np.tile([box, box, box], (n_frames, 1)),
                     unitcell_angles=np.tile([90.0, 90.0, 90.0], (n_frames, 1)))
oxygens = traj.topology.select("name O")
pairs = traj.topology.select_pairs(oxygens, oxygens)
r, g = md.compute_rdf(traj, pairs, r_range=(0.2, 1.0), n_bins=160)

r_peak = r[np.argmax(g)] * 10
print(f"First peak: r = {r_peak:.2f} Å, g = {g.max():.2f}")

# Number of neighbours in the first shell: integrate g(r) up to the first minimum
rho = len(oxygens) / box**3                       # molecules per nm^3
g_smooth = np.convolve(g, np.ones(7) / 7, mode="same")   # smooth out noise before finding the minimum
first_min = np.argmin(np.where((r > 0.30) & (r < 0.38), g_smooth, np.inf))
dr = r[1] - r[0]
n_first = 4 * np.pi * rho * np.sum(g[:first_min] * r[:first_min] ** 2) * dr
print(f"First minimum at {r[first_min]*10:.2f} Å; about {n_first:.1f} neighbours in the first shell")

plt.figure(figsize=(6, 3.5))
plt.plot(r * 10, g)
plt.axhline(1, color="grey", lw=0.8, ls=":")
plt.xlabel("O–O distance r / Å")
plt.ylabel("g(r)")
plt.title("Radial distribution function of TIP3P water at 298 K")
plt.tight_layout()
plt.show()

# %% [markdown]
# Experiment (X-ray scattering) gives the first peak at 2.80 Å with a height of 2.57, and about 4.3 neighbours when $g(r)$ is integrated up to 3.3 Å (Skinner *et al.*, *J. Chem. Phys.*, 2013, **138**, 074506). Note that our integration limit (the first minimum of TIP3P) is larger.
#
# ## 4. Motion: the self-diffusion coefficient
# As a molecule moves randomly, its mean squared displacement (MSD) grows in proportion to time. Einstein's relation in three dimensions is
#
# $$ \langle |\mathbf{r}(t) - \mathbf{r}(0)|^2 \rangle = 6Dt $$
#
# We use positions that were *not* wrapped back into the box, so that molecules can travel more than one box length.

# %%
positions = np.array(frames)[:, oxygens, :]          # nm, shape (frames, molecules, 3)
dt_ps = SAVE_EVERY_PS
max_lag = n_frames // 2
lags = np.arange(1, max_lag)
msd = np.array([np.mean(np.sum((positions[lag:] - positions[:-lag]) ** 2, axis=2)) for lag in lags])
time_ps = lags * dt_ps

fit = (time_ps > 5) & (time_ps < 40)                 # skip the short-time ballistic part
slope = np.polyfit(time_ps[fit], msd[fit], 1)[0]     # nm^2/ps
D = slope / 6 * 1e-2                                 # nm^2/ps -> cm^2/s
print(f"Self-diffusion coefficient D = {D:.2e} cm^2/s")
print("Experiment at 298 K: 2.30e-05 cm^2/s (Mills, J. Phys. Chem., 1973, 77, 685)")

plt.figure(figsize=(6, 3.5))
plt.plot(time_ps, msd * 100, label="simulation")
plt.plot(time_ps[fit], (6 * D * 1e2 * time_ps[fit]) * 100, "--", label="fit: 6Dt")
plt.xlabel("time / ps")
plt.ylabel("MSD / Å$^2$")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Questions
# 1. What does the first peak of $g(r)$ correspond to? Why does $g(r)$ approach 1 at large $r$?
# 2. How many neighbours are in the first shell? An ideal tetrahedral hydrogen-bonded network would give four. Why might the TIP3P model give more? (Look also at how weak the second peak is.)
# 3. The TIP3P model is known to make water diffuse too fast — about twice the experimental value. Compare your result with experiment. Why might a simple model with three point charges get the dynamics wrong while getting the structure roughly right?
# 4. Our box is small. The diffusion coefficient calculated in a small periodic box is known to be somewhat lower than in an infinite system. Would correcting for this improve or worsen the agreement with experiment?
# 5. Optional: change the water model to TIP4P-Ew (`app.ForceField("tip4pew.xml")` and `model="tip4pew"`). Repeat the simulation. Which model gives the better diffusion coefficient?
# 6. Optional: run at 350 K. How do $g(r)$ and $D$ change?
