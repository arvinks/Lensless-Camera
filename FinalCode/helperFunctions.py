import numpy as np
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt

def norm(x:np.ndarray):
    """
    Performs normalization from 0 to 1
    Parameter:
        - x: the array to normalize
    Returns:
        - The normalized array
    """
    abs_x = np.abs(x)
    return (abs_x - np.min(abs_x))/(np.max(abs_x)-np.min(abs_x))

def get_ssim(orig, recon):
    """
    Gets the structural similarity index of two images
    Parameters:
        - orig: The original image
        - recon: The new image
    Returns: 
        - The structural similarity index between the two images
    """
    if len(orig.shape) == 3:
        return (ssim(orig, recon, data_range = np.max(recon) - np.min(recon), channel_axis = 2))
    return (ssim(orig, recon, data_range = np.max(recon) - np.min(recon)))

def pad(input:np.ndarray, padding:int):
    """
    Zero pads all sizes of a matrix evenly
    Parameters:
        - input: the matrix to be padded
        - padding: the amount of padding to be added to each side
    Returns:
        - The zero padded input
    """
    if padding ==0:
        return input
    return np.pad(input, (padding, padding))

def unpad(input:np.ndarray, padding:int):
    """
    Removes padding from all sides of a matrix evenly
    Parameters:
        - input: the array to remove padding from
        - padding: the amount of padding to remove from all sides of input 
    Returns: 
        - The input with padding removed
    """
    if padding ==0:
        return input
    return (input[padding:-padding, padding:-padding])

def createImgPlot_cbar(data: list[np.ndarray] | np.ndarray, titles:list[str], x, y, figSize:tuple, figTitle = None, dpi = 500):
    """
    Creates either a single or group of plots with a colorbar representing the values of each plot
    Parameters:
        - data: either a list of numpy arrays or a numpy array to be plotted
        - titles: the title of each plot 
        - x: how many plots to be placed horizontally
        - y: how many plots to be placed vertically
        - figSize: a tuple containing the dimensions in inches of the plot
        - figTitle: the main title of the figure
        - dpi: the pixels-per-inch resolution of the image
    Returns:
        - None
    """
    if x*y != len(data):
        print(f"Data is {len(data)} points long, x and y are for {x*y} points of data")
        return None
    if len(titles) != len(data):
        print(f"Data is {len(data)} points long, titles are for {len(titles)} points of data")
        return None
    
    fig, axes = plt.subplots(y,x, figsize = (figSize[0],figSize[1]))
    if isinstance(data, list) and len(data) > 1:
        for ax, dataPt, title in zip(axes.flat, data, titles):
            im = ax.imshow(dataPt)
            ax.set_title(title)
            fig.colorbar(im, ax = ax, fraction = 0.0472, pad = 0.01)

    else:
        im = axes.imshow(data[0] if isinstance(data, list) else data)
        axes.set_title(titles[0] if isinstance(titles, list) else titles)
        fig.colorbar(im, ax = axes, fraction = 0.472, pad = 0.01)

    if figTitle != None:
        fig.suptitle(figTitle)
    fig.tight_layout()
    # fig.align_titles()
   
    fig.set_dpi(dpi)
    plt.show()

