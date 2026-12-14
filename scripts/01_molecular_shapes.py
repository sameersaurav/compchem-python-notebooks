# %% [markdown]
# # Experiment 1: The shapes of molecules
#
# **Aim.** Calculate the equilibrium geometries of CH$_4$, NH$_3$, H$_2$O and H$_2$S, and compare the bond angles with the predictions of VSEPR theory and with experiment.
#
# **Syllabus link.** Chemical bonding: VSEPR theory, hybridisation, effect of lone pairs.
#
# **What you will do.**
# 1. Build each molecule from its SMILES string with RDKit and get a rough 3D structure.
# 2. Optimise the structure with density functional theory (B3LYP/6-31G*) in PySCF.
# 3. Measure bond lengths and bond angles and compare them with experiment.
#

# %% [markdown]
# ## 0. Setup
# Open this notebook in Google Colab and run the next cell first. It installs the packages needed.

# %%
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "pyscf", "geometric", "rdkit", "py3Dmol"], check=True)

# %%
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from pyscf import gto, dft
from pyscf.geomopt.geometric_solver import optimize
import py3Dmol
import os, tempfile

# The geometry optimiser (geomeTRIC) prints a long log by default.
# This small settings file keeps it quiet, so that only our own results are shown.
QUIET = os.path.join(tempfile.gettempdir(), "quiet_geometric.ini")
with open(QUIET, "w") as f:
    f.write("[loggers]\nkeys=root\n[handlers]\nkeys=h\n[formatters]\nkeys=f\n"
            "[logger_root]\nlevel=WARNING\nhandlers=h\n"
            "[handler_h]\nclass=StreamHandler\nlevel=WARNING\nformatter=f\nargs=(sys.stderr,)\n"
            "[formatter_f]\nformat=%(message)s\n")

# %% [markdown]
# ## 1. From a name to a starting structure
# A SMILES string describes which atoms are bonded to which. RDKit adds the hydrogens and generates a rough 3D structure using a force field.

# %%
def smiles_to_xyz(smiles):
    """Return a list of (symbol, (x, y, z)) in angstrom from a SMILES string."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer()
    return [(a.GetSymbol(), tuple(conf.GetAtomPosition(a.GetIdx())))
            for a in mol.GetAtoms()]

def show(atoms):
    """Draw a molecule in the notebook."""
    xyz = f"{len(atoms)}\n\n" + "\n".join(f"{s} {x:.4f} {y:.4f} {z:.4f}" for s, (x, y, z) in atoms)
    view = py3Dmol.view(width=300, height=250)
    view.addModel(xyz, "xyz")
    view.setStyle({"stick": {}, "sphere": {"scale": 0.25}})
    view.zoomTo()
    return view.show()

molecules = {"CH4": "C", "NH3": "N", "H2O": "O", "H2S": "S"}
start = {name: smiles_to_xyz(smi) for name, smi in molecules.items()}
show(start["NH3"])

# %% [markdown]
# ## 2. Optimise with density functional theory
# The force-field structure is only a guess. We now let quantum mechanics find the geometry of lowest energy.

# %%
def optimise(atoms):
    mol = gto.M(atom=atoms, basis="6-31g*", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "b3lyp"
    mol_eq = optimize(mf, maxsteps=50, logIni=QUIET)
    return mol_eq.atom_coords(unit="Angstrom"), [mol_eq.atom_symbol(i) for i in range(mol_eq.natm)]

results = {}
for name, atoms in start.items():
    coords, symbols = optimise(atoms)
    results[name] = (symbols, coords)
    print(f"{name}: optimised")

# %% [markdown]
# ## 3. Measure bond lengths and angles
# The central atom is atom 0; the hydrogens follow.

# %%
def angle(a, b, c):
    """Angle a-b-c in degrees."""
    u, v = a - b, c - b
    return np.degrees(np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))

experiment = {"CH4": (1.087, 109.5), "NH3": (1.012, 106.7), "H2O": (0.958, 104.5), "H2S": (1.336, 92.1)}
lone_pairs = {"CH4": 0, "NH3": 1, "H2O": 2, "H2S": 2}

print(f"{'Molecule':8} {'lone pairs':>10} {'r(X-H) calc':>12} {'r expt':>7} {'angle calc':>11} {'angle expt':>11}")
for name, (symbols, xyz) in results.items():
    r = np.linalg.norm(xyz[1] - xyz[0])
    ang = angle(xyz[1], xyz[0], xyz[2])
    r_exp, a_exp = experiment[name]
    print(f"{name:8} {lone_pairs[name]:>10} {r:>12.3f} {r_exp:>7.3f} {ang:>11.1f} {a_exp:>11.1f}")

# %% [markdown]
# Experimental values: NIST Computational Chemistry Comparison and Benchmark Database (CCCBDB), https://cccbdb.nist.gov/ (bond lengths in Å, angles in degrees).
#
# ## Questions
# 1. How does the H–X–H angle change as the number of lone pairs on the central atom goes from 0 to 2? Is this what VSEPR theory predicts?
# 2. H$_2$O and H$_2$S both have two lone pairs, but their angles differ by about 12°. Suggest a reason. (Hint: think about the size of the central atom and how far the bonding pairs are from each other.)
# 3. The calculated bond lengths are slightly different from experiment. Repeat the calculation for H$_2$O with the larger basis set `cc-pvtz`. Do the results move closer to experiment? How much longer does the calculation take?
# 4. Optional: add PH$_3$ (SMILES `P`) to the list and compare it with NH$_3$.
