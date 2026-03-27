import numpy as np
import matplotlib.pyplot as plt
from skimage.restoration import unwrap_phase
from fft import fftshift
from hologram import Hologram
from visual import ReconstructedWave
from scipy.ndimage import gaussian_filter

def profile_test():
    d = 470
    h = Hologram.from_tif('data/008.tif')
    refs = list('data/ref4_000'+str(i)+'.tif' for i in range(1,5))
    h.divide_background_from_tif(refs)
    wave = ReconstructedWave(h.reconstruct(d))
    phase = wave.phase

    Y,X = h.mgrid - h.n//2
    x = X[200, 400:1000]
    y = Y[400:1000, 950]
    xprofile = unwrap_phase(phase[200, 400:1000]) / h.wavenumber
    yprofile = unwrap_phase(phase[400:1000, 950]) / h.wavenumber
    xfit = np.poly1d(np.polyfit(x, xprofile, 2))
    yfit = np.poly1d(np.polyfit(y, yprofile, 2))
    DPM = np.exp(-1j * h.wavenumber * (xfit(X)+yfit(Y)))

    apo = h.hologram * h.window
    ft = np.fft.fft2(apo)
    x_peak, y_peak = h.fourier_peak_centroid(ft)
    mask = h.mask.get_mask(x_peak, y_peak)
    G = h.ft_impulse_resp_func(d)
    psi = G * fftshift(np.fft.fft2(apo*DPM)*mask, [-x_peak, -y_peak])
    rec = ReconstructedWave(fftshift(np.fft.ifft2(fftshift(psi))))

    fig = wave.plot_all()
    fig.suptitle('Initial phase reconstruction')
    fig = rec.plot_all()
    fig.suptitle('Phase reconstruction after aberration compensation with profile fits')
    plt.show()

def shampoo_test(smooth=False, ravel=False):
    d = 470
    h = Hologram.from_tif('data/008.tif')
    refs = list('data/ref4_000'+str(i)+'.tif' for i in range(1,5))
    h.divide_background_from_tif(refs)
    wave = ReconstructedWave(h.reconstruct(d))
    phase_img = wave.phase_unwrap / h.wavenumber

    if smooth:
        s = gaussian_filter(phase_img, 50)
        high = np.percentile(phase_img, 99)
        low = np.percentile(phase_img, 1)
        s[high < phase_img] = high
        s[low > phase_img] = low
        phase_img = s

    Y,X = h.mgrid - h.n//2
    if not ravel:
        x = X[0, :]
        y = X[:, 0]
        v = np.array([np.ones(len(x)),x,y,x**2,x*y,y**2])
        coeff = np.linalg.lstsq(v.T, phase_img, rcond=None)[0]
        DPM = np.exp(-1j * h.wavenumber *
                     np.dot(v.T, coeff))
    else:
        x = np.ravel(X)
        y = np.ravel(Y)
        phase_img = np.ravel(phase_img)
        v = np.array([np.ones(len(x)),x,y,x**2,x*y,y**2])
        coeff = np.linalg.lstsq(v.T, phase_img, rcond=None)[0]
        DPM = np.exp(-1j * h.wavenumber *
                     np.dot(v.T, coeff).reshape(1200,1200))

    apo = h.hologram * h.window
    ft = np.fft.fft2(apo)
    x_peak, y_peak = h.fourier_peak_centroid(ft)
    mask = h.mask.get_mask(x_peak, y_peak)
    G = h.ft_impulse_resp_func(d)
    psi = G * fftshift(np.fft.fft2(apo*DPM)*mask, [-x_peak, -y_peak])
    rec = ReconstructedWave(fftshift(np.fft.ifft2(fftshift(psi))))

    fig = wave.plot_all()
    fig.suptitle('Initial phase reconstruction')
    fig = rec.plot_all()
    title = 'Phase reconstruction after shampoo aberration compensation'
    if smooth:
        title += '(with smoothing)'
    fig.suptitle(title)
    plt.show()

def flat_region_test():
    d = 470
    h = Hologram.from_tif('data/008.tif')
    refs = list('data/ref4_000'+str(i)+'.tif' for i in range(1,5))
    h.divide_background_from_tif(refs)
    wave = ReconstructedWave(h.reconstruct(d))
    phase = wave.phase

    Y,X = h.mgrid - h.n//2
    m = np.zeros_like(X)
    margin = 80
    m[:margin,:] = 1
    m[-margin:,:] = 1
    m[:,:margin] = 1
    m[:,-margin:] = 1
    m[370:1080,230:800] = 1
    x = (np.ma.array(X, mask=m)).compressed()
    y = (np.ma.array(Y, mask=m)).compressed()
    flat = (np.ma.array(unwrap_phase(phase) / h.wavenumber, mask=m)).compressed()
    plt.imshow(np.ma.array(unwrap_phase(phase) / h.wavenumber, mask=m))
    plt.show()
    v = np.array([np.ones_like(x), x, y, x**2, x*y, y**2])
    coeff = np.linalg.lstsq(v.T, flat, rcond=None)[0]
    fcm = np.zeros(X.shape)
    pol = np.array([np.ones_like(X), X, Y, X**2, X*Y, Y**2])
    for i in range(6):
        fcm += pol[i] * coeff[i]
    DPM = np.exp(-1j * h.wavenumber * fcm)

    apo = h.hologram * h.window
    ft = np.fft.fft2(apo)
    x_peak, y_peak = h.fourier_peak_centroid(ft)
    mask = h.mask.get_mask(x_peak, y_peak)
    G = h.ft_impulse_resp_func(d)
    psi = G * fftshift(np.fft.fft2(apo*DPM)*mask, [-x_peak, -y_peak])
    rec = ReconstructedWave(fftshift(np.fft.ifft2(fftshift(psi))))

    fig = wave.plot_all()
    fig.suptitle('Initial phase reconstruction')
    fig = rec.plot_all()
    fig.suptitle('Phase reconstruction after aberration compensation in flat region')
    plt.show()


if __name__ == '__main__':
    profile_test()
    shampoo_test()
    shampoo_test(ravel=True)
    shampoo_test(smooth=True)
    flat_region_test()
