import numpy as np
from scipy import stats
from helperFunctions import norm
from primaryFunctions import prop2D

def quantize(img, bitdepth, bit_range = None):
    """
    Adds quantization noise/quantizes the desired image
    parameters:
        - img: the image to quantize
        - bitdepth: the bit depth of the desired simulated sensor
        - bit_range: the minimum and maximum of the output image
    """
    if bit_range == None:
        bit_range = [np.min(img), np.max(img)]
    min_bit = bit_range[0]
    max_bit = bit_range[1]
    quant_img = np.round(norm(img) * max_bit).astype(np.float32)
    return quant_img

def simple_noise(image,noise_typ = "gauss"):
    """
    Simplified noise model
    Parameters:
        - noise_type: Adds different types of noise to images
        - image: the clean image to add noise to
    Returns: 
        - noisy: The noisy image
    """
    if noise_typ == "gauss":
        row,col= image.shape
        mean = 0
        var = 0.01
        sigma = var**0.5
        gauss = np.random.normal(mean,sigma,(row,col))
        gauss = norm(gauss.reshape(row,col)) * (np.max(image))/100
        noisy = image + gauss
        return noisy

    elif noise_typ == "poisson":
        vals = len(np.unique(image))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = np.random.poisson(image * vals) / float(vals)
        return noisy

    elif noise_typ == "sp":
        salt_ratio = 0.001
        pepper_ratio = 0.001
        row, col = image.shape
        salt = np.random.rand(row, col) < salt_ratio
        pepper = np.random.rand(row, col) < pepper_ratio
        noisy= image
        noisy[salt] = 1 * np.max(image)  # Salt noise
        noisy[pepper] = 0  # Pepper noise
        return noisy

def detailed_noise(img, exposure, wavelength, bitdepth, eta, sensitivity, dark_noise,  well_fill = 0, bit_range = None, rs = np.random.RandomState(10)):
    """
    EMVA 1288 Standard Noise
    This function adds photon shot noise and dark current noise to an image capture based on given parameters and then quantizes the image based on bit depth. 

    Variables:
    - img (np.array): the simulated image capture intensity with a default exposure of 1 second (W/um^2)
    - exposure (float): exposure time (s)
    - wavelength (float): light wavelength (um)
    - bitdepth (int): number of bits of ADU (will use 2**(bitdepth))
    - eta (float): quantum efficiency
    - sensitivity (float): analog to digital sensitivity per electron (AUD/e-)
    - dark_noise (float): number of electrons contributing to dark noise (e-)
    # - dark_signal (float): baseline number of electrons contributing to the dark noise (e-/s)
    - well_fill (int): number of electrons to fill the transistor well (e-)
    -bit_range array[2]: the minimum and maximum values for the quantized bit. Default [0, 2**(bitdepth)]
    - rs (np.radom.RandomState): random state for doing the calculation
    
    Outputs:
    - noise (np.array): the image with added noise
    """


    h = 6.626e-34
    c = 3e14 # c in um
    E = (h*c)/wavelength

    # Shot Noise
    mu_p = np.round((img * exposure)/E)
    shot_noise = rs.poisson(mu_p, mu_p.shape)

    # Electron conversion
    electrons = np.round(eta * shot_noise)
    # Full well:
    electrons[electrons > well_fill] = well_fill
    # Adding Dark Current
    electrons_out = np.round(rs.normal(scale = dark_noise, size = electrons.shape) + electrons)
    

    max_adu = int(2**bitdepth - 1)
    adu = (electrons_out * sensitivity).astype(np.int64)
    adu[adu>max_adu] = max_adu
    print(f"Max Noisy: {np.max(adu)}")
    # quantization
    # if bit_range == None:
        # bit_range = [0, 2**bitdepth - 1]
    # min_bit = bit_range[0]
    # max_bit = bit_range[1]
    noisy_img = quantize(adu, bitdepth, bit_range)
    # noise = np.round((adu - min_bit)/max_bit * ((2**bitdepth - 1))).astype(np.float32)

    return noisy_img



def noise_metrics(clean, noisy, patch=None):
    x, y = clean.astype(float), noisy.astype(float)
    n = y - x
    m = dict(
        sigma_n   = n.std(ddof=1),
        rmse      = np.sqrt(np.mean(n**2)),
        mae       = np.mean(np.abs(n)),
        sigma_mad = 1.4826*np.median(np.abs(n - np.median(n))), 
        bias      = n.mean(),                                     
        nsr       = n.std()/x.std(),
        snr_db    = 10*np.log10(np.var(x)/np.var(n)),
        skew      = stats.skew(n.ravel()),
        kurtosis  = stats.kurtosis(n.ravel()),   
    )
    m['frac_at_max'] = np.mean(y >= y.max())
    if patch is not None:
        p = y[patch]
        m['patch_mu_over_sigma'] = p.mean()/p.std(ddof=1)

def prop2D_stepped(Uin, Lxy, lambd, z_obs, z_src, h_map, n1, n2, source_xy, method='as', pol_s=0.5, pol_p=0.5, z_ref=None):

    Nx, Ny = Uin.shape
    Lx, Ly = Lxy
    dx, dy = Lx / Nx, Ly / Ny

    if z_ref is None:
        z_ref = float(h_map.min())

    x0, y0 = source_xy
    X, Y = np.meshgrid(np.arange(Nx)*dx, np.arange(Ny)*dy, indexing='xy')
    rho  = np.sqrt((X - x0)**2 + (Y - y0)**2)

    levels = np.unique(h_map)
    U_ref  = np.zeros_like(Uin, dtype=complex)

    for hk in levels:
        d_src = z_src - hk
        if d_src < 0:
            raise ValueError(f"Source (z={z_src}) is below facet at {hk}.")
        U_hk = prop2D(Uin, Lxy, lambd, d_src, method=method, n=n1)

        i_ang = np.arctan2(rho, np.maximum(d_src, 1e-30))
        cos_i = np.cos(i_ang)

        sin_t = (n1 / n2) * np.sin(i_ang)
        tir   = np.abs(sin_t) > 1.0          
        sin_t = np.clip(sin_t, -1.0, 1.0)
        cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin_t**2))

        rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)
        rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t)
        R  = pol_s * rs**2 + pol_p * rp**2
        R  = np.where(tir, 1.0, R)

        T_amp = np.sqrt(np.clip(1.0 - R, 0.0, 1.0))

        U_patch = (h_map == hk) * T_amp * U_hk
        d_ref   = hk - z_ref
        U_ref  += prop2D(U_patch, Lxy, lambd, d_ref, method=method, n=n2)

    d_obs = z_ref - z_obs
    return prop2D(U_ref, Lxy, lambd, d_obs, method=method, n=n2)
