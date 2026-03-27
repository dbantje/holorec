import numpy as np

from scipy.ndimage import gaussian_filter
from scipy.signal import tukey

from skimage.io import imread

__all__ = ['_load_image', '_load_avg', '_find_peak_centroid',
           'tukey2d', 'Mask', 'elliptical_mask', 'rectangular_mask', 'exclude_peak']

def _load_image(image_path):
    """
    Load an image from path ``image_path`` using scikit-image and numpy.
    """
    try:
        from PIL import Image
        return np.array(Image.open(image_path, 'r'), dtype=np.float64)
    except ImportError:
        return np.array(imread(image_path), dtype=np.float64)


def _load_avg(path_list):
    """
    Load the average of a list of images.
    """
    img_list = []
    for p in path_list:
        img_list.append(_load_image(p))
    img_list = np.array(img_list)

    return np.average(img_list, axis=0)


# def zero_filter(image):


def _find_peak_centroid(image, gaussian_width):
    """
    Smooth the image, find centroid of peak in the image.
    """
    smoothed_image = gaussian_filter(image, gaussian_width)
    return np.array(np.unravel_index(smoothed_image.argmax(),
                                     image.shape))


def tukey2d(N, M, alpha):
    """
    Two-dimensional tukey window.

    Parameters
    ----------
    N : int
        Size of window in first dimension
    M : int
        Size of window in second dimension
    alpha : float between 0 and 1
        Taper parameter of window

    Returns
    -------
    `~numpy.ndarray`
        The 2D window
    """
    x = tukey(N, alpha)
    if N is M:
        return x[:, np.newaxis] * x
    else:
        return x[:, np.newaxis] * tukey(M, alpha)


def elliptical_mask(sh, center_x, center_y, axes):
    """
    An elliptical mask.

    Parameters
    ----------
    N : int
        Size of mask
    center_x : int
        Center of mask in x direction
    center_y : int
        Center of mask in y direction
    radius : float
        Radial width of mask [pixels]

    Returns
    -------
    mask : `~numpy.ndarray`
        Binary-valued mask
    """
    x, y = np.mgrid[0:sh[0], 0:sh[1]]
    mask = np.zeros(sh)
    mask[((x-center_x)/axes[0])**2 + ((y-center_y)/axes[1])**2 < 1] = 1.0

    return mask


def exclude_peak(sh, peak, radius):
    """
    """
    axes = [radius, radius]
    xp,yp = peak
    excludemask = (np.abs(elliptical_mask(sh, xp, yp, axes)-1)
                   * np.abs(elliptical_mask(sh, sh[0]-xp, sh[1]-yp, axes)-1))

    return excludemask

def rectangular_mask(sh, center_x, center_y, half_sides):
    """
    A rectangular mask.

    Parameters
    ----------
    N : int
        Size of mask
    center_x : int
        Center of mask in x direction
    center_y : int
        Center of mask in y direction
    half_sides : `~numpy.ndarray` of floats
        Half side lengths of rectangle [pixels]

    Returns
    -------
    mask : `~numpy.ndarray`
        Binary-valued mask
    """
    x, y = np.mgrid[0:sh[0], 0:sh[1]]
    mask = np.zeros(sh)
    mask[np.abs(x-center_x) <= half_sides[0]] = 1.0
    mask[np.abs(y-center_y) <= half_sides[1]] = 1.0

    return mask
