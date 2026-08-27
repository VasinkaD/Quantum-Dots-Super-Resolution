# Super-resolution of Quantum Dots

This repository provides data and supplementary material for the paper: <br>
*Dominik Vašinka et al., Universal Computational Super-Resolution Framework for Imaging of Quantum Dots, ACS Nanoscience Au (2026)*

This publication is available at [ACS Nanoscience Au](https://doi.org/10.1021/acsnanoscienceau.5c00198).

## The repository structure:
The "Data" directory contains the measured low-resolution camera images presented in the manuscript, which are to be processed by the deep learning model stored in the "Model" directory. <be>
The files "func_file_Model.py," "func_file_Localization.py," and "func_file_Supplement.py" contain function definitions necessary for evaluating the Jupyter notebooks.

Sample_1.ipynb
- processing the first low-resolution camera image, i.e., the sparse image containing 4 quantum dots
- deep learning model reconstruction of the high-resolution image
- localization of the quantum dots using a Gaussian fit
- generates the reconstructed images presented in the manuscript
- evaluates the resolution and additional variables presented in the text

Sample_2.ipynb
- processing the second low-resolution camera image, i.e., blinking of the quantum dots
- deep learning model reconstruction of both high-resolution images
- localization of the blinking quantum dot using a Gaussian fit on the temporal difference of the images
- generates the reconstructed images presented in the manuscript
- evaluates the resolution and additional variables presented in the text

Sample_3.ipynb
- processing the third low-resolution camera image, i.e., the quantum dots in the WSe<sub>2</sub> monolayer
- deep learning model reconstruction of the high-resolution image
- generates the reconstructed image presented in the manuscript
- evaluates the resolution and additional variables presented in the text

Supplement.ipynb
- generates intermediate Gauss-Airy point spread functions and evaluates the performance
- generates point spread functions with optical aberrations and evaluates the performance
- visualizes the graphs presented in the supporting information of the manuscript
