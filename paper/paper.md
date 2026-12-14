---
title: 'Computational chemistry with Python: notebook experiments for undergraduate courses'
tags:
  - chemistry education
  - computational chemistry
  - Python
  - Jupyter
  - Google Colab
  - molecular dynamics
authors:
  - name: Sameer Saurav
    orcid: 0009-0002-0281-1977
    equal-contrib: true
    corresponding: true
    affiliation: 1
  - name: Shitanshu Bajpai
    equal-contrib: true
    affiliation: 2
affiliations:
  - name: Department of Chemistry, A.N.S. College, Nabinagar (Magadh University, Bodh Gaya), Bihar, India
    index: 1
  - name: University of New Hampshire, Durham, NH, United States
    index: 2
date: 14 December 2026
bibliography: paper.bib
---

# Summary

We wrote five Jupyter notebooks [@kluyver2016] in which undergraduate chemistry students do real molecular calculations and then check their answers against experiment. Students work out the shapes of small molecules, calculate an infrared spectrum, map the conformations of butane, follow an S~N~2 reaction over its barrier, and simulate liquid water. The code is all Python, and every package it uses is free: NumPy, SciPy and Matplotlib [@harris2020; @virtanen2020; @hunter2007], RDKit [@rdkit], PySCF with geomeTRIC [@sun2020; @wang2016], the Atomic Simulation Environment [@larsen2017], GFN2-xTB through tblite [@bannwarth2019; @tblite], OpenMM and MDTraj [@eastman2024; @mcgibbon2015], and py3Dmol [@rego2015]. The notebooks run in Google Colab. A student opens one in a browser, runs the first cell to install what is needed, and carries on; no programming background is expected. The notebooks and this paper are available at https://github.com/sameersaurav/compchem-python-notebooks.

# Statement of need

Most chemical research now involves some calculation, and much of the software costs nothing. Teaching has been slower to follow. Some instructors have added computational experiments to undergraduate laboratories [@martin1998; @esselman2016], and several courses now teach chemistry students Python through Jupyter notebooks [@weiss2017; @menke2020; @weiss2021; @cumby2023]. In most of this Python material, though, students learn to program, analyse data, or solve textbook equations numerically [@singh2025]. They rarely run a quantum-chemical or molecular dynamics calculation themselves. When they do, it is usually with licensed software in a computer laboratory, or through a remote web service [@buragohain2024].

We had in mind instructors who would like their students to try such calculations but have no chemistry software, no computer laboratory, or nobody to look after one. Since the notebooks need only a browser, they work as well in a small college as in a large university, and students can run them at home on their own laptops. The topics come straight from the general, physical and organic chemistry courses taught almost everywhere. An instructor can slot one notebook into an existing lab course, use all five in an elective on computational methods, or hand out the optional questions as small projects.

We also wanted students to get into the habit of asking how good a calculated number is. Each notebook sets its results beside measured values or accurate reference calculations [@cccbdb; @shimanouchi1972; @allinger1997; @parthiban2001; @skinner2013; @mills1973], and several of the questions ask students to account for the gap.

# Learning objectives and content

1. **Shapes of molecules.** Students optimise CH~4~, NH~3~, H~2~O and H~2~S with density functional theory (B3LYP/6-31G\*) and compare the H–X–H angles with what VSEPR theory predicts. H~2~S, with an angle of 92.8° (experiment 92.1°), shows where the simple model breaks down.
2. **Infrared spectra.** Students calculate frequencies and intensities for H~2~O and CO~2~ and find out why harmonic frequencies have to be scaled [@merrick2007]. The symmetric stretch of CO~2~ comes out with zero intensity, which makes the IR selection rule concrete. A question on D~2~O asks them to predict the isotope shift before calculating it.
3. **Conformations of butane.** Students scan the central C–C torsion with the MMFF94 force field [@halgren1996] and with GFN2-xTB, compare both against coupled-cluster values, and use the Boltzmann distribution to estimate how much of the gas is anti and how much gauche.
4. **An S~N~2 barrier.** Students drive Cl^−^ + CH~3~Cl → ClCH~3~ + Cl^−^ along a constrained reaction coordinate. They find the ion–dipole complexes and a transition state with a flat CH~3~ group, link the barrier height to the rate through the Arrhenius equation, and then switch on an implicit water model [@ehlert2021] to see the barrier rise.
5. **Liquid water.** Students run molecular dynamics on about 500 TIP3P water molecules [@jorgensen1983], using particle-mesh Ewald electrostatics [@essmann1995], and get the radial distribution function and the self-diffusion coefficient. TIP3P water diffuses too fast [@mark2001], which opens a discussion of what a simple model gets right and what it misses.

Every notebook opens with its aim and the course topic, explains each step beside the code that does it, and closes with four to six questions. Some questions ask students to change a molecule, a temperature or a model and run the calculation again.

# Instructional design and use

We assume students have met the chemistry in lectures but have never written a program. They run and edit our code instead of writing their own, so their time goes on the chemistry. The 3D viewers let them turn the molecules, and the S~N~2 transition state, around on screen. The notebooks do not depend on one another, and each fits into a three-hour lab. Run in sequence they make a five-week unit. Besides the executed notebooks, the repository holds plain-script versions of each, a table of expected results for instructors, and notes on reporting problems and contributing.

# Story of the project

The first author teaches undergraduate chemistry and did his doctoral work on molecular simulation. Over the years he found that students met quantum chemistry, spectroscopy and kinetics only as equations on a blackboard, while the free tools that research groups use every day could show them the same ideas at work. The two of us set out to build a small set of experiments that any instructor could open and run without help. We chose topics from the standard courses, kept each calculation small enough to finish in a Colab session, and checked every result against a published value before writing the questions around it.

# Teaching experience

All five notebooks have been run from start to finish in Google Colab and on an ordinary laptop without a graphics card, and the saved outputs in the repository come from those runs. We have not yet used them with a full class. When we do, we will add what we learn, including the questions students found hardest, to the repository.

# Acknowledgements

We thank the developers of the open-source packages these notebooks rely on.

# References
