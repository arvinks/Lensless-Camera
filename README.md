# Lensless Capstone Project
Currently, this is broken up into two sections: the "PhlatCam" section and the "NewFiles" section. 
## PhlatCam
The PhlatCam folder is just Matlab code that has been translated to Python. The original is available at https://github.com/vboomi/PhlatCam
Credit to the work done on these files belongs to Vivek Boominathan.
## NewFiles
### New_design.ipynb: 
This is my own implementation of the design file from PhlatCam. The difference mostly comes from changing the angular spectrum and Fresnel propagation transfer functions. 
### angularSpectrumPropTest.ipynb: 
This file ensures that the angular spectrum is being done correctly which is done by comparing my propagation to Chromatix. This file also contains functions that do the propagation on the GPU. 
- If this file is used with GPU's, ensure that it is being done with the correct GPU. This file will likely be set to using "MPS" in PyTorch which is only compatible with Macs. There is also the MLX library, I have not checked what it's entire compatibility range is, but it also works with Macs.

### TestCalibration_PhaseMask.ipynb: 
File does an initial test calibration. It has not been used to actually decode an image. That will be done at a later step. It uses the MLX library, if that is not compatible use the regular "prop2D" function, remove the "mx.eval" functions, and replace "mx." with "np."
