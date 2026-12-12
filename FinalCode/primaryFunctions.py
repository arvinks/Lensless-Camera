import numpy as np
from scipy.signal import fftconvolve

def perlin2D(res:np.ndarray, subsample:np.ndarray, ngrads:int = 16, seed:int = 10):
    """
    This function returns a [res,res] matrix of Perlin Noise
    Parameters:
        res: a 2D array that controls the size of the grid
        subsample: a 2D array that controls how far apart points are within the grid and frequency of noise
        ngrads: number of gradient vectors that can be chosen from
        seed: the random seed initialization
    
    Returns:
        noise: a 2D array of the perlin noise generated
    """
    fade = lambda x: (6 * np.power(x, 5)) - (15 * np.power(x, 4)) + (10 * np.power(x, 3))

    np.random.seed(seed)
    # Define grid parameters:
    ## Grid points
    sample = 1/subsample
    x,y = np.meshgrid(sample[0]* np.arange(1, res[0]+1), sample[1] * np.arange(1, res[1]+1))
    
    ## Defining the grid
    x0 = np.floor(x).astype(int) # Left
    x1 = x0 + 1 # Right
    y0 = np.floor(y).astype(int) # Bottom 
    y1 = y0 + 1 # Top

    # Create the permutation table
    p = np.random.permutation(np.arange(256, dtype = int))
    p = np.stack([p,p]).flatten()

    # Define the gradient vectors
    angles = np.linspace(0, np.pi * 2 * (ngrads - 1) / ngrads, ngrads) # (ngrads - 1) / ngrads prevents there from being 0 and 2pi, which are equivalent vectors
    gradient = np.array([np.cos(angles), np.sin(angles)])

    # find the distances/weights of the point to the corners
    dx0 = x - x0
    dx1 = x - x1
    dy0 = y - y0
    dy1 = y - y1

    ## Smooth weights for interpolation
    i = fade(dx0) # Smooth x
    j = fade(dy0) # Smooth y

    # Get the gradient
    grad_index = lambda x, y: p[(p[x % 255] + y) % 255] % (ngrads) # helps find the gradient index from 0 to ngrads
    ## Find the gradient indicies
    gi00 = grad_index(x0, y0)
    gi10 = grad_index(x1, y0)
    gi01 = grad_index(x0, y1)
    gi11 = grad_index(x1, y1)
    ## Get the gradient vector
    g00 = gradient[:, gi00]
    g10 = gradient[:, gi10]
    g01 = gradient[:, gi01]
    g11 = gradient[:, gi11]

    # Compute the dot product
    n00 = g00[0, :, :] * dx0 + g00[1, :, :] * dy0
    n10 = g10[0, :, :] * dx1 + g10[1, :, :] * dy0
    n01 = g01[0, :, :] * dx0 + g01[1, :, :] * dy1
    n11 = g11[0, :, :] * dx1 + g11[1, :, :] * dy1

    # Interpolation
    ## Bottom edge
    nx0 = n00 + i * (n10 - n00)
    ## Top edge
    nx1 = n01 + i * (n11 - n01)
    ## Total interpolation
    noise = nx0 + j * (nx1 - nx0)
    return noise

def prop2D(Uin:np.ndarray, Lxy:list, lambd:float, z:float):
    """
    Propagates an array representing a field using angular spectrum
    Parameters:
        - Uin: the field to be propagated
        - Lxy: the size of the array in the same units as lambd and z
        - lambd: the wavelength of light
        - z: the distance to propagate
    Returns:
        - Uin_prop: the propagated field
    """
    Nx, Ny = Uin.shape
 
    Lx, Ly = Lxy
    
    fs_x = Nx/Lx
    fs_y = Ny/Ly

    fx = (np.arange(Nx) - (Nx - 1)/2) / Nx * fs_x
    fy = (np.arange(Ny) - (Ny - 1)/2) / Ny * fs_y

    Fx, Fy = np.meshgrid(fx, fy, indexing = 'xy')
    

    bp = np.sqrt(Fx ** 2 + Fy ** 2) < (1/lambd)


    H = bp * np.exp(1j * 2 * np.pi * z * np.sqrt(1/(lambd**2) - Fx ** 2 - Fy ** 2))
        


    H = bp * np.exp(1j*2*np.pi*(z/lambd) * bp * (1-0.5*lambd**2 * (Fx ** 2 + Fy ** 2)))
    
    A0 = np.fft.fft2(Uin, axes = (0,1))
    A0 = np.fft.fftshift(A0, axes = (0,1))
    Az = A0 * H

    Az = np.fft.ifftshift(Az, axes = (0,1))
    Uin_prop = np.fft.ifft2(Az, axes = (0,1))
    return Uin_prop

def genPhaseMask(psf: np.ndarray, wavelength:float, pixSize:float, z:float, numIters:int):
    """
    Generates the the phase mask needed to represented the input PSF.
    Parameters:
        - psf: The PSF that the phase mask will recreate
        - wavelength: the wavelength of light
        - pixSize: the pixel dimensions of the phase mask
        - z: how far the phase mask is from sensor plane
        - numIters: how many iterations to refine the mask
    Returns:
        - phM: The masks phase shift from zero to 2 pi
        - Mm: The masks phase shift from -pi to pi
        - MsA: The amplitude of light at the mask (the PSF)
    """
    M_amp = np.sqrt(psf)
    Ms = M_amp

    netLenXY = np.multiply(psf.shape, pixSize)

    for _ in range(numIters):
        Mm = prop2D(Ms, netLenXY, wavelength, -z)
        Mm = Mm / np.abs(Mm)

        # Handle nan
        Mm = np.nan_to_num(Mm)

        phM = np.angle(Mm)

        phM[phM < 0] = 2 * np.pi + phM[phM < 0]
        if np.min(phM) > np.pi:
            phM = phM - np.pi

        Mm = np.exp(1j * phM)

        Ms = prop2D(Mm, netLenXY, wavelength, z)
        Ms = np.sqrt(psf) * np.exp(1j * np.angle(Ms))
        MsA = np.abs(Ms) ** 2
        
        

    phM = np.angle(Mm)
    phM[phM < 0] = 2 * np.pi + phM[phM < 0]


    return phM, Mm, MsA

def quantPhaseMask(phM, lambd, dn, dh):
    """
    Discretizes the phase mask for fabrication
    Parameters:
        - phM: the phase of the mask
        - lambd: the wavelength of light
        - dn: the change in refractive index from the material surrounding the camera to the substrate of the mask
        - dh: height increments of the mask
    """
    c = lambd / (2 * np.pi * dn)
    phMh = phM * c
    phMhq = dh * np.floor(phMh/dh)
    phMq = phMhq / c
    # im = plt.imshow(phMhq, cmap = 'jet', aspect = 'equal', origin = 'lower')
    print(f"Max height - \nContinuous {np.max(phMh[:]):.2f}um\nQuantized: {np.max(phMhq[:]):0.2f}um")
    return phMhq, phMq


def convolve(a:np.ndarray, b:np.ndarray, mode:str = "same"):
    """
    Fourier convolution between 'a' and 'b'
    Parameters:
    - a: matrix or image to do convolution on
    - b: matrix or image to do convolution with
    - mode: what output size to use ('same', 'full', 'valid')
    Returns:
        The convolution of 'a' and 'b'
    """
    return fftconvolve(a, b, mode) 

def recon(p:np.ndarray, b:np.ndarray, gam:float = 0):
    """
    Performs Weiner-deconvolution
    Parameters:
        - p: the PSF of the system
        - b: the amplitude reading of a simulated image
        - gam: regularization parameter
    """
    f_p = np.fft.fftshift(np.fft.fft2(p, axes = (0,1)), axes = (0,1))

    f_b = np.fft.fftshift(np.fft.fft2(b, axes = (0,1)), axes = (0,1))
    top = np.conj(f_p) * f_b
    bottom = np.abs(f_p)**2 + gam
    return np.fft.ifftshift(np.fft.ifft2(top/bottom, axes = (0,1)), axes = (0,1))
