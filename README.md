# Lensless Capstone Project
Currently, this is broken up into three sections: the "PhlatCam", "NewFiles", and "FinalCode". 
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

## FinalCode
Contains
- primaryFunctions: mask design, propagation, quantization, single mask modeling, and single mask reconstruction
- helperFunctions: plotting, normalization, padding and padding removal, and getting the SSIM
- realismSimFunctions: image quantization noise, a simplistic noise model, an in-depth noise model, a reflections function, and a function for getting noise metrics
- Model: contains the design model for the dual phase mask system. Primarily helps with designing the mask size based on system specifications
- DualMaskProp: Allows for approximating a dual phase mask system propagation. It breaks an image up into a grid and propagates each one with a localized system PSF. The larger the grid metric is, the closer it is to a realistic simulation, but it also takes considerably more time and memory.
- dualMaskSpacing: tests the input power to power reaching the sensor based on different mask spacings. 
  
