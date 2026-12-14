# %% [markdown]
# # Experiment 3: Conformations of butane
#
# **Aim.** Calculate how the energy of butane changes as the molecule twists about its central C–C bond, find the anti, gauche and eclipsed conformations, and estimate how many molecules are in each conformation at room temperature.
#
# **Syllabus link.** Stereochemistry: conformational analysis, Newman projections, torsional strain. Thermodynamics: the Boltzmann distribution.
#
# **What you will do.**
# 1. Build butane and rotate the C1–C2–C3–C4 dihedral angle in 10° steps, relaxing the rest of the molecule at each step with a classical force field (MMFF94).
# 2. Repeat the scan in 30° steps with a fast quantum-mechanical method (GFN2-xTB).
# 3. Compare both with accurate reference values and use the energies to estimate the anti:gauche ratio.
#

# %% [markdown]
# ## 0. Setup

# %%
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "rdkit", "ase", "tblite", "py3Dmol"], check=True)

# %%
import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms
from ase import Atoms
from ase.constraints import FixInternals
from ase.optimize import BFGS
from tblite.ase import TBLite

EV_TO_KCAL = 23.0605
KCAL_TO_KJ = 4.184

# %% [markdown]
# ## 1. Build butane
# Atoms 0, 1, 2 and 3 are the four carbon atoms, so the dihedral angle 0–1–2–3 is the C1–C2–C3–C4 angle you would see in a Newman projection along C2–C3.

# %%
butane = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
AllChem.EmbedMolecule(butane, randomSeed=1)
AllChem.MMFFOptimizeMolecule(butane)
DIHEDRAL = (0, 1, 2, 3)

# %% [markdown]
# ## 2. Force-field scan (MMFF94)
# At each angle we hold the dihedral fixed and let every other bond length and angle relax. This is called a *relaxed scan*.

# %%
props = AllChem.MMFFGetMoleculeProperties(butane)
angles_ff = np.arange(0, 361, 10)
energies_ff = []
for phi in angles_ff:
    mol = Chem.Mol(butane)
    rdMolTransforms.SetDihedralDeg(mol.GetConformer(), *DIHEDRAL, float(phi))
    ff = AllChem.MMFFGetMoleculeForceField(mol, props)
    ff.MMFFAddTorsionConstraint(*DIHEDRAL, False, float(phi), float(phi), 1e4)
    ff.Minimize(maxIts=2000)
    energies_ff.append(ff.CalcEnergy())          # kcal/mol
energies_ff = np.array(energies_ff) - min(energies_ff)
print(f"MMFF scan: {len(angles_ff)} points")

# %% [markdown]
# ## 3. Quantum-mechanical scan (GFN2-xTB)
# GFN2-xTB is a *semi-empirical* quantum method: it treats the electrons with quantum mechanics but uses many simplifications, so it runs quickly. We use ASE to hold the dihedral fixed while the rest of the molecule relaxes.

# %%
def xtb_relaxed_energy(phi):
    mol = Chem.Mol(butane)
    conf = mol.GetConformer()
    rdMolTransforms.SetDihedralDeg(conf, *DIHEDRAL, float(phi))
    atoms = Atoms([a.GetSymbol() for a in mol.GetAtoms()], positions=conf.GetPositions())
    atoms.calc = TBLite(method="GFN2-xTB", verbosity=0)
    atoms.set_constraint(FixInternals(dihedrals_deg=[[atoms.get_dihedral(*DIHEDRAL), list(DIHEDRAL)]]))
    BFGS(atoms, logfile=None).run(fmax=0.01, steps=500)
    return atoms.get_potential_energy() * EV_TO_KCAL

angles_xtb = np.arange(0, 181, 30)
energies_xtb = np.array([xtb_relaxed_energy(phi) for phi in angles_xtb])
energies_xtb -= energies_xtb.min()
print(f"GFN2-xTB scan: {len(angles_xtb)} points")

# %% [markdown]
# ## 4. Plot and compare
# Accurate reference values come from coupled-cluster calculations extrapolated to the complete basis set limit (Allinger *et al.*, *J. Chem. Phys.*, 1997, **106**, 5143): gauche 0.62, eclipsed (120°) 3.31 and syn (0°) 5.51 kcal/mol above anti.

# %%
reference = {0: 5.51, 60: 0.62, 120: 3.31, 180: 0.0}   # kcal/mol; gauche minimum is near 65 degrees

plt.figure(figsize=(7, 4))
plt.plot(angles_ff, energies_ff, "-", label="MMFF94 force field")
plt.plot(angles_xtb, energies_xtb, "o--", label="GFN2-xTB")
plt.plot(list(reference), list(reference.values()), "k*", ms=12, label="reference (CCSD(T))")
plt.xlabel("C1–C2–C3–C4 dihedral angle / degrees")
plt.ylabel("relative energy / kcal mol$^{-1}$")
plt.xticks(range(0, 361, 60))
plt.legend()
plt.tight_layout()
plt.show()

def at(angles, energies, phi):
    return energies[list(angles).index(phi)]

print(f"{'conformation':22} {'MMFF':>6} {'xTB':>6} {'reference':>10}   (kcal/mol)")
for label, phi in [("syn (0)", 0), ("gauche (60)", 60), ("eclipsed (120)", 120), ("anti (180)", 180)]:
    print(f"{label:22} {at(angles_ff, energies_ff, phi):6.2f} {at(angles_xtb, energies_xtb, phi):6.2f} {reference[phi]:10.2f}")
print("\nThe true gauche minimum is near 65 degrees, so the gauche values at exactly 60 degrees are slightly high.")

# %% [markdown]
# ## 5. How many molecules are gauche at room temperature?
# There are two gauche conformations (+60° and −60°) and one anti. By the Boltzmann distribution,
#
# $$ \frac{N_\text{gauche}}{N_\text{anti}} = 2\,\exp\!\left(-\frac{\Delta E}{RT}\right) $$

# %%
R = 1.987e-3          # kcal mol^-1 K^-1
T = 298.15
gauche_region = (angles_ff > 30) & (angles_ff < 100)
for label, dE in [("MMFF", energies_ff[gauche_region].min()),
                  ("GFN2-xTB", at(angles_xtb, energies_xtb, 60)),
                  ("reference", 0.62)]:
    ratio = 2 * np.exp(-dE / (R * T))
    print(f"{label:10}: dE(gauche - anti) = {dE:.2f} kcal/mol -> gauche fraction = {ratio / (1 + ratio):.0%}")

# %% [markdown]
# ## Questions
# 1. Draw Newman projections for the conformations at 0°, 60°, 120° and 180°, and explain the order of their energies.
# 2. Which method agrees better with the reference values for each conformation? Why might a force field get the eclipsed barrier wrong? (Hint: force fields describe torsions with a few fitted parameters.)
# 3. With the reference energies, about 60% of butane molecules are anti at room temperature. At what temperature would the gauche and anti populations be equal? Is this a sensible result?
# 4. Repeat the force-field scan for ethane (SMILES `CC`). You need an H–C–C–H dihedral: list the atoms with `[(a.GetIdx(), a.GetSymbol()) for a in mol.GetAtoms()]` and pick one hydrogen on each carbon. How does the barrier compare with the experimental value of about 2.9 kcal/mol?
