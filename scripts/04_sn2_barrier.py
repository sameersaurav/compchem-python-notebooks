# %% [markdown]
# # Experiment 4: The energy barrier of an $\mathrm{S_N2}$ reaction
#
# **Aim.** Follow the reaction Cl$^-$ + CH$_3$Cl → ClCH$_3$ + Cl$^-$ step by step, find its transition state and energy barrier, and see how the barrier controls the rate through the Arrhenius equation.
#
# **Syllabus link.** Organic reaction mechanisms ($\mathrm{S_N2}$, Walden inversion); chemical kinetics (activation energy, Arrhenius equation, transition state theory).
#
# **What you will do.**
# 1. Define a *reaction coordinate*: $\xi = r(\text{C–Cl}_a) - r(\text{C–Cl}_b)$. It is negative when the carbon is bonded to Cl$_a$, zero halfway, and positive when it is bonded to Cl$_b$.
# 2. Hold $\xi$ fixed at a series of values and let the rest of the system relax, using the GFN2-xTB method. This maps the energy along the reaction path.
# 3. Find the transition state and the barrier, look at its structure, and repeat the calculation in water.
#

# %% [markdown]
# ## 0. Setup

# %%
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "ase", "tblite", "py3Dmol"], check=True)

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from ase import Atoms
from ase.constraints import FixInternals
from ase.optimize import BFGS
from tblite.ase import TBLite
import py3Dmol

EV_TO_KCAL = 23.0605

# %% [markdown]
# ## 1. The starting structure
# Atom 0 is carbon, atom 1 is Cl$_a$ (bonded to carbon at the start), atom 2 is the incoming chloride Cl$_b$, and atoms 3–5 are hydrogens. The chloride approaches from the back, opposite to Cl$_a$.

# %%
hydrogens = [(1.03 * np.cos(t), 1.03 * np.sin(t), 0.36) for t in np.radians([0, 120, 240])]
start = Atoms("CClClHHH", positions=[(0, 0, 0), (0, 0, -1.80), (0, 0, 3.3)] + hydrogens)

def xi(atoms):
    """Reaction coordinate: r(C-Cl_a) - r(C-Cl_b), in angstrom."""
    return atoms.get_distance(0, 1) - atoms.get_distance(0, 2)

def slide_to(atoms, target):
    """Move the CH3 group along the Cl...Cl axis until xi equals the target value."""
    p0 = atoms.get_positions()
    axis = (p0[2] - p0[1]) / np.linalg.norm(p0[2] - p0[1])
    def error(s):
        trial = atoms.copy()
        p = p0.copy(); p[[0, 3, 4, 5]] += s * axis
        trial.set_positions(p)
        return xi(trial) - target
    s = brentq(error, -3, 3)
    p = p0.copy(); p[[0, 3, 4, 5]] += s * axis
    atoms.set_positions(p)

# %% [markdown]
# ## 2. Scan along the reaction coordinate
# Because the reaction is symmetric (Cl$_a$ and Cl$_b$ are the same element), we only need to scan from the reactant side to the midpoint ($\xi = 0$). The other half is its mirror image.

# %%
def scan(solvent=None, xis=np.round(np.arange(-1.8, 0.001, 0.1), 2)):
    atoms = start.copy()
    energies, frames = [], []
    for target in xis:
        atoms.set_constraint()
        slide_to(atoms, target)
        atoms.calc = TBLite(method="GFN2-xTB", charge=-1, verbosity=0, solvation=solvent)
        atoms.set_constraint(FixInternals(bondcombos=[[target, [[0, 1, 1.0], [0, 2, -1.0]]]]))
        BFGS(atoms, logfile=None).run(fmax=0.02, steps=500)
        energies.append(atoms.get_potential_energy() * EV_TO_KCAL)
        frames.append(atoms.copy())
    return xis, np.array(energies), frames

def separated_reactants(solvent=None):
    """Energy of CH3Cl + Cl- far apart."""
    ch3cl = Atoms("CClHHH", positions=[(0, 0, 0), (0, 0, -1.80)] + hydrogens)
    ch3cl.calc = TBLite(method="GFN2-xTB", charge=0, verbosity=0, solvation=solvent)
    BFGS(ch3cl, logfile=None).run(fmax=0.01)
    cl = Atoms("Cl")
    cl.calc = TBLite(method="GFN2-xTB", charge=-1, verbosity=0, solvation=solvent)
    return (ch3cl.get_potential_energy() + cl.get_potential_energy()) * EV_TO_KCAL

xis, E_gas, frames = scan()
E_gas -= separated_reactants()
print(f"Gas-phase scan: {len(xis)} points")

# %%
def mirror(x, y):
    return np.concatenate([x, -x[-2::-1]]), np.concatenate([y, y[-2::-1]])

x_full, y_full = mirror(xis, E_gas)
plt.figure(figsize=(7, 4))
plt.plot(x_full, y_full, "o-")
plt.axhline(0, color="grey", lw=0.8, ls=":")
plt.xlabel(r"reaction coordinate $\xi$ = r(C–Cl$_a$) − r(C–Cl$_b$) / Å")
plt.ylabel("energy relative to Cl$^-$ + CH$_3$Cl / kcal mol$^{-1}$")
plt.title("Cl$^-$ + CH$_3$Cl → ClCH$_3$ + Cl$^-$ (gas phase, GFN2-xTB)")
plt.tight_layout()
plt.show()

well = E_gas.min()
ts = E_gas[-1]
print(f"Ion–dipole complex:            {well:6.1f} kcal/mol (relative to separated reactants)")
print(f"Transition state:              {ts:6.1f} kcal/mol")
print(f"Central barrier (TS − complex): {ts - well:6.1f} kcal/mol")

# %% [markdown]
# **Reference values** (high-level W1/W2 calculations and experiment, enthalpies at 0 K; Parthiban, de Oliveira and Martin, *J. Phys. Chem. A*, 2001, **105**, 895): the complex lies about 10.5 kcal/mol below the separated reactants, the transition state about 2.7–3.1 kcal/mol above them, so the central barrier is about 13–14 kcal/mol.
#
# ## 3. The structure of the transition state
# At $\xi = 0$ the carbon is halfway between the two chlorine atoms. Look at the three hydrogens.

# %%
ts_geom = frames[-1]
angles = [ts_geom.get_angle(1, 0, h) for h in (3, 4, 5)]
print(f"C–Cl distances at the TS: {ts_geom.get_distance(0, 1):.2f} and {ts_geom.get_distance(0, 2):.2f} Å")
print(f"Cl_a–C–H angles at the TS: {', '.join(f'{a:.1f}' for a in angles)} degrees")
print(f"Cl_a–C–H angle in the reactant: {frames[0].get_angle(1, 0, 3):.1f} degrees")

xyz = f"{len(ts_geom)}\n\n" + "\n".join(f"{s} {x:.4f} {y:.4f} {z:.4f}"
                                        for s, (x, y, z) in zip(ts_geom.get_chemical_symbols(), ts_geom.positions))
view = py3Dmol.view(width=350, height=250)
view.addModel(xyz, "xyz")
view.setStyle({"stick": {}, "sphere": {"scale": 0.25}})
view.zoomTo()
view.show()

# %% [markdown]
# ## 4. From barrier to rate: the Arrhenius equation
# The rate constant depends on the barrier $E_a$ as $k = A\,e^{-E_a/RT}$. Two useful consequences:

# %%
R = 1.987e-3   # kcal mol^-1 K^-1
T = 298.15
print(f"An error of 1 kcal/mol in E_a changes k by a factor of {np.exp(1 / (R * T)):.1f} at {T:.0f} K.")
Ea = ts - well
print(f"With E_a = {Ea:.1f} kcal/mol, raising T from 298 K to 308 K multiplies k by "
      f"{np.exp(-Ea / (R * 308.15)) / np.exp(-Ea / (R * T)):.1f}.")

# %% [markdown]
# ## 5. The same reaction in water
# In water, the small chloride ion is strongly solvated. The charge is spread over two chlorines in the transition state, so it is solvated less well. We repeat the scan with an implicit model of water (ALPB), which treats the solvent as a continuous medium.

# %%
_, E_water, _ = scan(solvent=("alpb", "water"))
E_water -= separated_reactants(solvent=("alpb", "water"))
print(f"Water scan done")

plt.figure(figsize=(7, 4))
plt.plot(*mirror(xis, E_gas), "o-", label="gas phase")
plt.plot(*mirror(xis, E_water), "s-", label="water (ALPB)")
plt.axhline(0, color="grey", lw=0.8, ls=":")
plt.xlabel(r"reaction coordinate $\xi$ / Å")
plt.ylabel("relative energy / kcal mol$^{-1}$")
plt.legend()
plt.tight_layout()
plt.show()
print(f"Barrier relative to separated reactants: gas {E_gas[-1]:.1f}, water {E_water[-1]:.1f} kcal/mol")

# %% [markdown]
# ## Questions
# 1. Explain the shape of the gas-phase curve: why are there two wells, and what holds the ion–dipole complex together?
# 2. In the transition state, the Cl–C–H angles are close to 90°. What does this tell you about the geometry of the CH$_3$ group? Relate this to the Walden inversion.
# 3. How does GFN2-xTB compare with the reference values? Using the Arrhenius result above, how large an error in the rate constant does the error in the barrier cause?
# 4. Why does water raise the barrier so much? Why does the ion–dipole well almost disappear in water?
# 5. Optional: change the incoming nucleophile to F$^-$ (replace the second `Cl` in `"CClClHHH"` by `F`). The reaction is no longer symmetric, so scan the full range of $\xi$ from −1.8 to +1.8 Å. Is the reaction exothermic?
