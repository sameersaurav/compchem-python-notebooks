# Computational chemistry with Python: notebook experiments for undergraduate courses

Five Jupyter notebooks that let undergraduate chemistry students carry out real molecular calculations: quantum-chemical, semi-empirical and molecular dynamics. Everything is written in Python, uses only free and open-source software, and runs in **Google Colab**, so students need only a web browser and a Google account. Nothing has to be installed.

Each notebook follows the same pattern: the aim and the course topic it covers, a set-up cell, the calculation in short explained steps, a comparison with experiment or with accurate reference values, and four to six questions for students.

## Who it is for

- **Students:** undergraduate chemistry students (roughly second and third year) who have met bonding, spectroscopy, conformational analysis, kinetics and the states of matter in lectures. No programming experience is needed. Students run and modify the code; they do not write programs from scratch.
- **Teachers:** anyone teaching physical or organic chemistry who wants a computational laboratory, an elective course or a short project without access to special computers or licensed software.

## The experiments

| # | Notebook | Chemistry | Methods and packages | Open in Colab |
|---|---|---|---|---|
| 1 | `01_molecular_shapes` | VSEPR: geometries of CH4, NH3, H2O and H2S | DFT (B3LYP/6-31G*): RDKit, PySCF, geomeTRIC, py3Dmol | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sameersaurav/compchem-python-notebooks/blob/main/notebooks/01_molecular_shapes.ipynb) |
| 2 | `02_ir_spectra` | IR frequencies and intensities of H2O and CO2; selection rules; isotope effect | DFT Hessian: PySCF, geomeTRIC, Matplotlib | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sameersaurav/compchem-python-notebooks/blob/main/notebooks/02_ir_spectra.ipynb) |
| 3 | `03_butane_conformations` | Torsional energy of butane; Newman projections; Boltzmann populations | MMFF94 force field and GFN2-xTB: RDKit, ASE, tblite | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sameersaurav/compchem-python-notebooks/blob/main/notebooks/03_butane_conformations.ipynb) |
| 4 | `04_sn2_barrier` | Cl⁻ + CH3Cl SN2 reaction: transition state, Walden inversion, Arrhenius equation, solvent effect | GFN2-xTB with ALPB solvation: ASE, tblite, SciPy, py3Dmol | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sameersaurav/compchem-python-notebooks/blob/main/notebooks/04_sn2_barrier.ipynb) |
| 5 | `05_water_md` | Liquid water: radial distribution function and self-diffusion coefficient | Molecular dynamics (TIP3P, PME): OpenMM, MDTraj | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sameersaurav/compchem-python-notebooks/blob/main/notebooks/05_water_md.ipynb) |

The notebooks are independent of each other and can be used in any order. Notebooks 1 and 2 introduce quantum chemistry, 3 and 4 energy surfaces and kinetics, and 5 statistical mechanics of liquids.

## Learning objectives

After working through the notebooks, students should be able to:

1. Relate calculated bond angles to VSEPR theory and explain where the simple model fails (H2S).
2. Explain how vibrational frequencies and IR intensities arise from the curvature of the energy and the change in dipole moment, why harmonic frequencies are scaled, and how isotopic substitution changes them.
3. Draw a torsional energy profile, identify anti, gauche and eclipsed conformations, and use the Boltzmann distribution to estimate populations.
4. Describe a reaction path, locate a transition state, connect the barrier to the rate constant through the Arrhenius equation, and explain why a polar solvent changes the barrier.
5. Explain what a molecular dynamics simulation does, and obtain the structure (g(r)) and a transport property (diffusion coefficient) of a liquid.
6. In every case, judge how good a calculated number is by comparing it with experiment or with a more accurate calculation.

## How to run the notebooks

**In Google Colab (recommended):**

1. Click an "Open in Colab" badge above, or go to https://colab.research.google.com and choose *File > Open notebook > GitHub*, then paste this repository's address.
2. Run the first code cell. It installs the packages that notebook needs (this takes a minute or two).
3. Run the remaining cells in order, or use *Runtime > Run all*.

**On your own computer (optional):** with Python 3.10 or newer,

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

The `scripts/` folder holds the same notebooks as plain Python files in jupytext "percent" format, which are easier to read, compare and edit with an ordinary text editor.

Notebook 5 (molecular dynamics) is the slowest. It can be shortened by reducing `PRODUCTION_PS` in its first cell, at the cost of noisier results.

## Using the notebooks in a course

- **Laboratory session:** one notebook per three-hour session. Students run the notebook, answer the questions in a text cell, and submit the saved notebook.
- **Elective or course unit:** all five notebooks over five weeks, with the optional questions as extension work.
- **Lecture demonstration:** the 3D viewers (py3Dmol) and the plots can be shown in class, for example the planar CH3 group at the SN2 transition state or the IR selection rule for CO2.
- **Project:** the optional questions (other molecules, other nucleophiles, other water models, other temperatures) can be extended into a short project.

The saved notebooks in this repository contain all outputs, so a teacher can see the expected results without running anything.

## Expected results

These are the results in the saved notebooks. Small differences between runs and package versions are normal, especially in notebook 5.

| Notebook | Quantity | Calculated | Reference |
|---|---|---|---|
| 1 | H–X–H angle in CH4, NH3, H2O, H2S | 109.5°, 105.9°, 103.8°, 92.8° | 109.5°, 106.7°, 104.5°, 92.1° (NIST CCCBDB) |
| 2 | H2O frequencies, scaled by 0.96 | 1642, 3572, 3691 cm⁻¹ | 1595, 3657, 3756 cm⁻¹ (Shimanouchi 1972) |
| 2 | CO2 frequencies, scaled by 0.96 | 621 (×2), 1315, 2337 cm⁻¹; symmetric stretch IR-inactive | 667, 1333, 2349 cm⁻¹ |
| 3 | Butane gauche / eclipsed / syn, relative to anti | MMFF 0.84 / 4.13 / 5.21; GFN2-xTB 0.69 / 2.57 / 4.95 kcal/mol | 0.62 / 3.31 / 5.51 kcal/mol (Allinger et al. 1997) |
| 4 | SN2 ion–dipole complex / transition state / central barrier | −10.0 / +0.6 / 10.6 kcal/mol (gas); barrier 21.1 kcal/mol in water | about −10.5 / +2.7 to 3.1 / 13 to 14 kcal/mol (Parthiban et al. 2001) |
| 5 | Density; first g(r) peak; self-diffusion coefficient | 0.987 g/cm³; 2.78 Å (height 2.68); 5.1 × 10⁻⁵ cm²/s | 0.997 g/cm³; 2.80 Å (height 2.57); 2.30 × 10⁻⁵ cm²/s |

The too-fast diffusion of TIP3P water and the too-low SN2 barrier from GFN2-xTB are known limitations of these models, and the notebooks ask students to discuss them.

Versions used for these results: PySCF 2.15.1, geomeTRIC 1.1.1, RDKit 2026.09.2, ASE 3.29.0, tblite (latest from pip), OpenMM 8.6.1, MDTraj 1.11.2.

## Repository layout

```
notebooks/   the five notebooks, executed, with outputs and figures
scripts/     the same notebooks as plain Python files (jupytext percent format)
paper/       the JOSE paper (paper.md, paper.bib)
```

## Contributing and support

Problems, corrections and new experiments are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report a problem, suggest a change or ask for help.

## Licence

Code: MIT License (`LICENSE`). Teaching text and figures: CC BY 4.0 (`LICENSE-CONTENT.md`). You are free to use and adapt these notebooks in your own courses.

## How to cite

If you use these notebooks, please cite them using the information in `CITATION.cff` (GitHub shows a "Cite this repository" button).
