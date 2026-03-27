import numpy as np
import matplotlib.pyplot as plt

def polystack2d(x, y, order):
    """
    Returns stacked monomers of a 2D all one polynomial.

    Parameters
    ----------
    x : array_like
        x values of the domain.
    y : array_like
        y values of the domain.
    order : int
        Polynomial order.

    Returns
    -------
    `~numpy.ndarray`
        The monomer stack.

    Notes
    -----
    The monomers are arranged from order zero to polynomial order
    and within each order with with increasing order in x.

    """
    stack = []
    for d in range(0,order+1):
        for i in range(d+1):
            stack.append(x**i * y**(d-i))

    return np.array(stack)


def margin_fit_mask(sh, margin):
    """
    """
    m = np.zeros(sh)
    if margin > 0:
        m[:margin,:] = 1
        m[-margin:,:] = 1
        m[:,:margin] = 1
        m[:,-margin:] = 1

    return m


def peak_mask(ft, peak_radius=7, peaks=2, center_radius=10):
    """
    """
    from img_tools import _find_peak_centroid
    abs_ft = np.abs(ft)
    N = ft.shape[0]
    x,y = np.mgrid[0:N, 0:N]
    abs_ft[(x-N//2)**2 + (y-N//2)**2 < center_radius**2] = 0
    abs_ft[:N//2, :] = 0
    mask = np.ones(ft.shape)

    for i in range(peaks):
        xp,yp = _find_peak_centroid(abs_ft, 0)
        mask[(x-xp)**2 + (y-yp)**2 < peak_radius**2] = 0
        mask[(x+xp-N)**2 + (y+yp-N)**2 < peak_radius**2] = 0
        abs_ft *= mask

    return mask


def FFT(array):
    """
    """
    return np.fft.fftshift(np.fft.fft2(array))


def IFFT(array):
    """
    """
    return np.fft.ifft2(np.fft.fftshift(array))

def peak_to_fouriermode(N, x, y, d):
    """
    """
    X,Y = d * np.mgrid[:N,:N]
    dk = 2 * np.pi * np.ptp(np.fft.fftfreq(N, d)) / N
    kx = (x-N//2) * dk
    ky = (y-N//2) * dk
    mode = np.exp(1j * (kx*X + ky*Y))

    return mode

def add_mode(img, N, x, y, d, color='red'):
    """
    """
    from matplotlib.colors import to_rgba_array
    mode_color = to_rgba_array(color)
    gs_img = grayscale_img(img)

    X,Y = d * np.mgrid[:N,:N]
    dk = 2 * np.pi * np.ptp(np.fft.fftfreq(N, d)) / N
    kx = (x-N//2) * dk
    ky = (y-N//2) * dk
    k = np.sqrt(kx**2 + ky**2)
    mode = np.exp(1j * (kx*X + ky*Y))
    sigma = 100 * (np.sqrt(2) / (N*dk))

    treshold = np.percentile(mode.real, 100-sigma*k)
    mask = mode.real > treshold
    gs_img[mask] = mode_color

    return gs_img

def get_frame(region, width):
    shift = max(1, width//2)
    e1 = np.abs(np.roll(region, shift, axis=0) - region)
    e2 = np.abs(np.roll(region, shift, axis=1) - region)
    mask = np.logical_or(e1 != 0, e2 != 0)
    for i in range(1, width):
        mask = np.logical_or(mask, np.roll(mask, -i, axis=0))
        mask = np.logical_or(mask, np.roll(mask, -i, axis=1))

    return mask

def add_frame(img, region, width=3, color='red'):
    from matplotlib.colors import to_rgba_array

    mask = get_frame(region, width)
    framecolor = to_rgba_array(color)
    img[mask] = framecolor
    return img

def grayscale_img(img):
    cm = plt.cm.gray
    norm = plt.Normalize(vmin=img.min(), vmax=img.max())

    return cm(norm(img))

def seq_rec_mask(sh, seq):
    l,t,w,h = seq
    mask = np.zeros(sh)
    mask[t:t+h,l:l+w] = 1

    return mask
