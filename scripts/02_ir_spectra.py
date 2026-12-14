# %% [markdown]
# # Experiment 2: Calculating an infrared spectrum
#
# **Aim.** Calculate the vibrational frequencies and IR intensities of H$_2$O and CO$_2$, draw their IR spectra, and compare them with experiment.
#
# **Syllabus link.** Molecular spectroscopy: vibrational spectra, normal modes, the harmonic oscillator, IR selection rules.
#
# **What you will do.**
# 1. Optimise each molecule with DFT (B3LYP/6-31G*).
# 2. Calculate the Hessian (second derivatives of the energy) and from it the normal modes and frequencies.
# 3. For each mode, calculate how much the dipole moment changes during the vibration. This decides how strongly the mode absorbs IR light.
# 4. Plot the spectrum.
#

# %% [markdown]
# ## 0. Setup

# %%
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "pyscf", "geometric"], check=True)

# %%
import os, tempfile
import numpy as np
import matplotlib.pyplot as plt
from pyscf import gto, dft
from pyscf.hessian import thermo
from pyscf.geomopt.geometric_solver import optimize

# Keep the geometry optimiser quiet (see Experiment 1).
QUIET = os.path.join(tempfile.gettempdir(), "quiet_geometric.ini")
with open(QUIET, "w") as f:
    f.write("[loggers]\nkeys=root\n[handlers]\nkeys=h\n[formatters]\nkeys=f\n"
            "[logger_root]\nlevel=WARNING\nhandlers=h\n"
            "[handler_h]\nclass=StreamHandler\nlevel=WARNING\nformatter=f\nargs=(sys.stderr,)\n"
            "[formatter_f]\nformat=%(message)s\n")

def b3lyp(mol):
    mf = dft.RKS(mol)
    mf.xc = "b3lyp"
    return mf

# %% [markdown]
# ## 1. Frequencies from the Hessian
# Near its minimum, the energy of a molecule behaves like a set of springs. The Hessian is the matrix of force constants. Diagonalising it (after weighting by the atomic masses) gives the normal modes and their frequencies.
#
# ## 2. Intensities from the dipole moment
# A mode absorbs IR light only if the dipole moment changes as the atoms move. We move the atoms a little forwards and backwards along each mode and calculate the dipole moment each time:
#
# $$ I \propto \left|\frac{d\boldsymbol{\mu}}{dQ}\right|^2 $$
#
# where $Q$ is the normal coordinate.

# %%
E2_PER_AMU_TO_KM_PER_MOL = 974.864   # converts |dmu/dQ|^2 from atomic units (e^2/amu) to km/mol

def ir_spectrum(atoms, step=0.01):
    """Return frequencies (cm^-1) and IR intensities (km/mol) for a molecule."""
    mol = optimize(b3lyp(gto.M(atom=atoms, basis="6-31g*", verbose=0)), logIni=QUIET)
    mf = b3lyp(mol)
    mf.kernel()
    hessian = mf.Hessian().kernel()
    modes = thermo.harmonic_analysis(mol, hessian)
    freqs, vectors = modes["freq_wavenumber"], modes["norm_mode"]

    x0 = mol.atom_coords()                          # in bohr
    intensities = []
    for v in vectors:
        dipoles = []
        for sign in (+1, -1):
            displaced = mol.set_geom_(x0 + sign * step * v, unit="Bohr", inplace=False)
            mf_d = b3lyp(displaced)
            mf_d.kernel()
            dipoles.append(mf_d.dip_moment(unit="AU", verbose=0))
        dmu_dQ = (dipoles[0] - dipoles[1]) / (2 * step)
        intensities.append(E2_PER_AMU_TO_KM_PER_MOL * np.dot(dmu_dQ, dmu_dQ))
    return np.real(freqs), np.array(intensities)

molecules = {
    "H2O": "O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59",
    "CO2": "C 0 0 0; O 0 0 1.16; O 0 0 -1.16",
}
spectra = {}
for name, atoms in molecules.items():
    spectra[name] = ir_spectrum(atoms)
    print(f"{name}: done")

# %% [markdown]
# ## 3. Compare with experiment
# The harmonic model and the approximate DFT method both make calculated frequencies a little too high. A standard correction is to multiply them by a *scaling factor*; for B3LYP/6-31G* it is about 0.96.

# %%
SCALE = 0.960
experiment = {   # observed fundamentals, cm^-1
    "H2O": {"bend": 1595, "symmetric stretch": 3657, "antisymmetric stretch": 3756},
    "CO2": {"bend (x2)": 667, "symmetric stretch": 1333, "antisymmetric stretch": 2349},
}
for name, (freqs, ints) in spectra.items():
    print(f"\n{name}")
    print(f"{'calc':>8} {'scaled':>8} {'intensity / km mol-1':>22}")
    for f, i in zip(freqs, ints):
        print(f"{f:8.0f} {f*SCALE:8.0f} {i:22.1f}")
    print("Experiment:", ", ".join(f"{k} {v}" for k, v in experiment[name].items()))

# %% [markdown]
# Experimental frequencies: T. Shimanouchi, *Tables of Molecular Vibrational Frequencies, Consolidated Volume I*, NSRDS-NBS 39 (NIST, 1972). Scaling factor: Merrick, Moran and Radom, *J. Phys. Chem. A*, 2007, **111**, 11683 (0.9614 for B3LYP/6-31G(d), rounded here to 0.96).
#
# ## 4. Draw the spectra
# Real absorption bands have a width. We give each line a Lorentzian shape of width 20 cm$^{-1}$.

# %%
def broaden(freqs, ints, grid, width=20.0):
    spec = np.zeros_like(grid)
    for f, i in zip(freqs, ints):
        spec += i * (width / 2) ** 2 / ((grid - f) ** 2 + (width / 2) ** 2)
    return spec

grid = np.linspace(400, 4000, 3601)
fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
for ax, (name, (freqs, ints)) in zip(axes, spectra.items()):
    ax.plot(grid, broaden(freqs * SCALE, ints, grid), color="k")
    for f in experiment[name].values():
        ax.axvline(f, color="tab:red", ls="--", lw=0.8)
    ax.set_title(f"{name} (calculated, scaled); red lines: experiment")
    ax.set_ylabel("absorbance (arb.)")
axes[-1].set_xlabel("wavenumber / cm$^{-1}$")
axes[-1].invert_xaxis()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Questions
# 1. How many vibrational modes do H$_2$O and CO$_2$ have? Check your answer against the $3N-6$ and $3N-5$ rules.
# 2. The calculated intensity of the symmetric stretch of CO$_2$ is essentially zero. Explain why, using the change in dipole moment during this vibration. How would you observe this vibration experimentally?
# 3. Why do the two bending modes of CO$_2$ have the same frequency?
# 4. Isotope effect: predict the frequencies of D$_2$O before you calculate them. Then, inside `ir_spectrum`, change the call to `thermo.harmonic_analysis(mol, hessian, mass=[15.995, 2.014, 2.014])` and run the water calculation again. (The energy and the Hessian do not change; only the masses do.) Compare the ratio of the H$_2$O and D$_2$O stretching frequencies with $\sqrt{2}$ (expected if the oxygen atom did not move) and with about 1.37 (expected from the reduced masses of O–H and O–D). Which is closer, and why?
# 5. Scaling improves the CO$_2$ frequencies but moves the water stretches *below* experiment. A single scaling factor is an average over many molecules and modes. What does this tell you about using scaled frequencies to identify bands?
# 6. Optional: calculate the spectrum of formaldehyde, `"C 0 0 0; O 0 0 1.21; H 0 0.94 -0.59; H 0 -0.94 -0.59"`, and identify the C=O stretch.
