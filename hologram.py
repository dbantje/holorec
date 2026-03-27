import numpy as np
from numpy.fft import fftshift as SHIFT

from utils import *
from cropping_tools import *
from img_tools import *
from visual import *

from scipy.ndimage import gaussian_filter

class Hologram(object):
    def __init__(self, hologram, wavelength=6.328e-4, dx=7.4e-3, dy=7.4e-3,
                 auto_crop=True):
        """

        Parameters
        ----------

        auto_crop : bool
            Crop to square automatically? Default is true.
        """
        # load and crop hologram
        if auto_crop:
            self.hologram = _crop_to_square(hologram)
        else:
            self.hologram = _manual_crop(hologram)

        # hologram metadata
        self.n = self.hologram.shape[0]
        self.wavelength = wavelength
        self.wavenumber = 2*np.pi / self.wavelength
        self.dx = dx
        self.dy = dy
        self.mgrid = np.mgrid[0:self.n, 0:self.n]

        # background and flat reference
        self.background = np.ones_like(self.hologram)
        self.flat = None

        # set reconstruction defaults
        self.taper = 0.14
        self.window = tukey2d(self.n, self.n, self.taper)
        self.mask_radius = 0.13 * self.n
        self.center_radius = 15
        self.fit_mask = margin_fit_mask((self.n, self.n),
                                        int(250*self.taper))
        self.reference_dpm = np.ones_like(self.hologram)
        self.bg_peak_mask = np.ones_like(self.hologram)

    @classmethod
    def from_tif(cls, hologram_path, **kwargs):
        """
        Load a hologram from a TIF file.

        This class method takes the path to the TIF file as the first argument.
        All other arguments are the same as `~reconstruction.Hologram`.

        Parameters
        ----------
        hologram_path : str
            Path to the hologram to load
        """
        hologram = _load_image(hologram_path)
        return cls(hologram, **kwargs)

    def set_background(self, bg, sigma=5,  auto_crop=True, filter_bg=True):
        """
        """
        # load and crop background image
        if auto_crop:
            crop = _crop_to_square(bg)
        else:
            crop = _manual_crop(bg)

        self.background = crop

        if filter_bg:
            self.bg_peak_mask = self.filter_background()

        self.background = gaussian_filter(crop, sigma)

    def set_background_from_tif(self, bg_path, auto_crop=True, filter_bg=True):
        """
        """
        # list input string if necessary
        if type(bg_path) is str:
            bg_path = [bg_path]

        bg = _load_avg(bg_path)
        self.set_background(bg, auto_crop=auto_crop, filter_bg=filter_bg)

    def filter_background(self, peak_radius=7, peaks=2):
        """
        """
        bg_ft = FFT(self.background * self.window)
        mask = peak_mask(bg_ft, center_radius=self.center_radius)

        self.background = np.abs(IFFT(bg_ft * mask))
        return mask

    def set_flat(self, flat, propagation_distance, auto_crop=True):
        """
        """
        # load and crop flat reference image
        if auto_crop:
            crop = _crop_to_square(flat)
        else:
            crop = _manual_crop(flat)

        self.flat = crop
        self.reference_dpm = self.flat_dpm(propagation_distance)

    def set_flat_from_tif(self, flat_path, propagation_distance, auto_crop=True):
        """
        """
        # list input string if necessary
        if type(flat_path) is str:
            flat_path = [flat_path]

        flat = _load_avg(flat_path)
        self.set_flat(flat, propagation_distance, auto_crop=auto_crop)

    def flat_dpm(self, propagation_distance, order=2):
        """
        """
        from skimage.restoration import unwrap_phase
        # smooth background for hologram division
        smoothed_bg = gaussian_filter(self.background, 3)

        # apodize hologram
        apodized_hologram = (self.flat/smoothed_bg) * self.window

        # fourier spectrum
        ft_hologram = FFT(apodized_hologram) * self.bg_peak_mask

        # mask and shift spectrum
        x_peak, y_peak = self.fourier_peak_centroid(ft_hologram)
        mask = self.fourier_mask(x_peak, y_peak)
        masked_ft = ft_hologram * mask
        shifted_ft_hologram = np.roll(masked_ft,
                                      [self.n//2-x_peak, self.n//2-y_peak],
                                      axis=(0,1))

        # reconstruct image
        G = self.ft_impulse_resp_func(propagation_distance)
        psi = shifted_ft_hologram * G
        reconstructed_wave = SHIFT(IFFT(psi))

        return self.get_dpm(reconstructed_wave, self.fit_mask)

    def reconstruct(self, propagation_distance, apply_DPM=False):
        """
        Reconstruct the image using the Huygens convolution method.

        Parameters
        ----------
        propagation_distance : float
            The distance that the wave diffracted at the hologram is
            numerically propagated.
        apply-DPM : bool
            Calculate and apply digital phase mask in a second run?
            Default is False.
        """
        # smooth background for hologram division
        smoothed_bg = gaussian_filter(self.background, 3)

        # apodize hologram
        apodized_hologram = ((self.hologram/smoothed_bg) * self.window
                             * self.reference_dpm)

        # fourier spectrum
        ft_hologram = FFT(apodized_hologram) * self.bg_peak_mask

        # mask and shift spectrum
        x_peak, y_peak = self.fourier_peak_centroid(ft_hologram)
        mask = self.fourier_mask(x_peak, y_peak)
        masked_ft = ft_hologram*mask
        shifted_ft_hologram = np.roll(masked_ft,
                                      [self.n//2-x_peak, self.n//2-y_peak],
                                      axis=(0,1))

        # reconstruct image
        G = self.ft_impulse_resp_func(propagation_distance)
        psi = shifted_ft_hologram * G
        reconstructed_wave = SHIFT(IFFT(psi))

        # digital phase mask
        if apply_DPM:
            DPM = self.get_dpm(reconstructed_wave, self.fit_mask)
            ft_hologram = FFT(apodized_hologram * DPM)
            masked_ft = ft_hologram*mask
            shifted_ft_hologram = np.roll(masked_ft,
                                          [self.n//2-x_peak, self.n//2-y_peak],
                                          axis=(0,1))
            psi = shifted_ft_hologram * G
            reconstructed_wave = SHIFT(IFFT(psi))

        return reconstructed_wave

    def reconstruct_debug_show(self, propagation_distance, apply_DPM=False):
        """
        Same as ~hologram.reconstruct but each step is plotted for debugging.
        """
        import matplotlib.pyplot as plt
        kwargs = dict(cmap='gray')

        # smooth background for hologram division
        smoothed_bg = gaussian_filter(self.background, 3)

        # apodize hologram
        apodized_hologram = ((self.hologram/smoothed_bg) * self.window
                             * self.reference_dpm)
        plt.figure()
        plt.imshow(np.abs(apodized_hologram), **kwargs)
        plt.title('Apodized hologram')
        plt.show()

        # fourier spectrum
        ft_hologram = FFT(apodized_hologram) * self.bg_peak_mask
        x_peak, y_peak = self.fourier_peak_centroid(ft_hologram)
        plt.figure()
        log_cmap(ft_hologram)
        plt.plot(y_peak, x_peak, 'ro')
        plt.title('Fourier spectrum with peak position')
        plt.show()

        # mask and shift spectrum
        mask = self.fourier_mask(x_peak, y_peak)
        masked_ft = ft_hologram*mask
        shifted_ft_hologram = np.roll(masked_ft,
                                      [self.n//2-x_peak, self.n//2-y_peak],
                                      axis=(0,1))
        plt.figure()
        low = self.n//2 - int(self.mask_radius) - 20
        high = self.n//2 + int(self.mask_radius) + 20
        centre = (high-low)//2
        log_cmap(shifted_ft_hologram[low:high, low:high])
        plt.plot(centre, centre, 'ro')
        plt.title('Shifted and masked Fourier spectrum')
        plt.show()

        # reconstruct image
        G = self.ft_impulse_resp_func(propagation_distance)
        psi = shifted_ft_hologram * G
        reconstructed_wave = SHIFT(IFFT(psi))
        wave = ReconstructedWave(reconstructed_wave)
        plt.imshow(wave.intensity, **kwargs)
        plt.title('Reconstructed intensity')
        plt.show()
        plt.imshow(wave.phase, **kwargs)
        plt.title('Reconstructed phase')
        plt.show()
        plt.imshow(wave.phase_unwrap, **kwargs)
        plt.title('Reconstructed phase, unwrapped')
        plt.show()

        # digital phase mask
        if apply_DPM:
            DPM = self.get_dpm(reconstructed_wave, self.fit_mask)
            plt.figure()
            plt.imshow(np.angle(DPM), **kwargs)
            plt.title('Digital phase mask')
            plt.show()
            ft_hologram = FFT(apodized_hologram * DPM)
            masked_ft = ft_hologram*mask
            shifted_ft_hologram = np.roll(masked_ft,
                                          [self.n//2-x_peak, self.n//2-y_peak],
                                          axis=(0,1))
            psi = shifted_ft_hologram * G
            reconstructed_wave = SHIFT(IFFT(psi))
            wave = ReconstructedWave(reconstructed_wave)
            plt.imshow(wave.intensity, **kwargs)
            plt.title('Reconstructed intensity (after aberration compensation)')
            plt.show()
            plt.imshow(wave.phase, **kwargs)
            plt.title('Reconstructed phase (after aberration compensation)')
            plt.show()
            plt.imshow(wave.phase_unwrap, **kwargs)
            plt.title('Reconstructed phase, unwrapped (after aberration compensation)')
            plt.show()

        return reconstructed_wave

    def reconstruct_debug_save(self, propagation_distance, apply_DPM=False, path='./'):
        """
        Same as ~hologram.reconstruct but each step is plotted
        and saved to `path` for debugging.
        """
        import matplotlib.pyplot as plt
        kwargs = dict(cmap='gray')

        # smooth background for hologram division
        smoothed_bg = gaussian_filter(self.background, 3)

        # apodize hologram
        apodized_hologram = ((self.hologram/smoothed_bg) * self.window
                             * self.reference_dpm)
        plt.figure()
        plt.imshow(np.abs(apodized_hologram), **kwargs)
        plt.title('Apodized hologram')
        plt.savefig(path+'apo.png', dpi=200)
        plt.close()

        # fourier spectrum
        ft_hologram = FFT(apodized_hologram) * self.bg_peak_mask
        x_peak, y_peak = self.fourier_peak_centroid(ft_hologram)
        plt.figure()
        log_cmap(ft_hologram)
        plt.plot(y_peak, x_peak, 'ro')
        plt.title('Fourier spectrum with peak position')
        plt.savefig(path+'ft_peak.png', dpi=200)
        plt.close()

        # mask and shift spectrum
        mask = self.fourier_mask(x_peak, y_peak)
        masked_ft = ft_hologram*mask
        shifted_ft_hologram = np.roll(masked_ft,
                                      [self.n//2-x_peak, self.n//2-y_peak],
                                      axis=(0,1))
        plt.figure()
        low = self.n//2 - int(self.mask_radius) - 20
        high = self.n//2 + int(self.mask_radius) + 20
        centre = (high-low)//2
        log_cmap(shifted_ft_hologram[low:high, low:high])
        plt.plot(centre, centre, 'ro')
        plt.title('Shifted and masked Fourier spectrum')
        plt.savefig(path+'ft_shift.png', dpi=200)
        plt.close()

        G = self.ft_impulse_resp_func(propagation_distance)
        psi = shifted_ft_hologram * G
        reconstructed_wave = SHIFT(IFFT(psi))
        wave = ReconstructedWave(reconstructed_wave)
        plt.imsave(path+'intensity.png', wave.intensity, **kwargs)
        plt.imsave(path+'phase.png', wave.phase, **kwargs)
        plt.imsave(path+'phase_unwrap.png', wave.phase_unwrap, **kwargs)

        # digital phase mask
        if apply_DPM:
            DPM = self.get_dpm(reconstructed_wave, self.fit_mask)
            plt.figure()
            plt.imshow(np.angle(DPM), **kwargs)
            plt.title('Digital phase mask')
            plt.savefig(path+'DPM.png', dpi=200)
            plt.close()
            ft_hologram = FFT(apodized_hologram * DPM)
            masked_ft = ft_hologram*mask
            shifted_ft_hologram = np.roll(masked_ft,
                                          [self.n//2-x_peak, self.n//2-y_peak],
                                          axis=(0,1))
            psi = shifted_ft_hologram * G
            reconstructed_wave = SHIFT(IFFT(psi))
            wave = ReconstructedWave(reconstructed_wave)
            plt.imsave(path+'intensity_compensated.png', wave.intensity, **kwargs)
            plt.imsave(path+'phase_compensated.png', wave.phase, **kwargs)
            plt.imsave(path+'phase_unwrap_compensated.png', wave.phase_unwrap, **kwargs)


        return reconstructed_wave

    def ft_impulse_resp_func(self, propagation_distance):
        """
        Calculate the Fourier transform of impulse response function, sometimes
        represented as ``G`` in the literature.

        For reference, see Eqn 3.22 of Schnars & Juptner (2002) Meas. Sci.
        Technol. 13 R85-R101 [1]_,

        .. [1] http://x-ray.ucsd.edu/mediawiki/images/d/df/Digital_recording_numerical_reconstruction.pdf

        Parameters
        ----------
        propagation_distance : float
            Propagation distance [m]

        Returns
        -------
        G : `~numpy.ndarray`
            Fourier transform of impulse response function
        """
        x, y = self.mgrid - self.n/2
        first_term = (self.wavelength**2 * (x + self.n**2 * self.dx**2 /
                      (2.0 * propagation_distance * self.wavelength))**2 /
                      (self.n**2 * self.dx**2))
        second_term = (self.wavelength**2 * (y + self.n**2 * self.dy**2 /
                       (2.0 * propagation_distance * self.wavelength))**2 /
                       (self.n**2 * self.dy**2))
        G = np.exp(-1j * self.wavenumber * propagation_distance *
                   np.sqrt(1.0 - first_term - second_term))
        return G

    def center_mask(self, radius):
        """
        A circular, centered mask.

        Parameters
        ----------
        radius : float
            The radius of the mask.

        Returns
        -------
        mask : `~numpy.ndarray`
            Binary-valued mask.
        """
        mask = np.zeros_like(self.hologram)
        h = self.n // 2
        x,y = self.mgrid
        mask[(x-h)**2 + (y-h)**2 < radius**2] = 1

        return mask

    def fourier_mask(self, x_peak, y_peak):
        """
        Calculate the mask used to filter the fourier transform of the hologram.
        """
        h = self.n//2
        mask = np.roll(self.center_mask(self.mask_radius),
                       [x_peak-h, y_peak-h], axis=(0,1))
        mask *= np.abs(self.center_mask(self.center_radius)-1)
        mask[:self.n//2, :] = 0

        return mask

    def fourier_peak_centroid(self, ft):
        """
        Calculate the centroid of the signal spike in Fourier space near the
        frequencies of the real image.

        Parameters
        ----------
        fourier_arr : `~numpy.ndarray`
            Fourier-transform of the hologram

        Returns
        -------
        pixel : `~numpy.ndarray`
            Pixel at the centroid of the spike in Fourier transform of the
            hologram near the real image.
        """
        abs_ft = np.abs(ft)
        abs_ft = abs_ft * np.abs(self.center_mask(self.center_radius)-1)
        abs_ft[:self.n//2, :] = 0
        spectrum_centroid = _find_peak_centroid(abs_ft, 0)

        return spectrum_centroid

    def get_dpm(self, rec, mask, order=2):
        from skimage.restoration import unwrap_phase

        Y,X = self.mgrid - self.n//2
        phase_img = unwrap_phase(np.ma.array(np.angle(rec), mask=mask))

        flat = (phase_img/self.wavenumber).compressed()
        x = (np.ma.array(X, mask=mask)).compressed()
        y = (np.ma.array(Y, mask=mask)).compressed()

        v = polystack2d(x,y, order).T
        coeff = np.linalg.lstsq(v, flat, rcond=None)[0]
        fcm = np.tensordot(polystack2d(X,Y,order),
                           coeff,
                           axes=[[0,], [0,]])
        dpm = np.exp(-1j * self.wavenumber * fcm)

        return dpm

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    import numpy as np

    d = 470
    h = Hologram.from_tif('data/008.tif')
    refs = list('data/ref4_000'+str(i)+'.tif' for i in range(1,5))
    h.set_background_from_tif(refs, filter_bg=False)
    wave = ReconstructedWave(h.reconstruct(d))

    wave.plot_all()
    plt.figure()
    plt.imshow(wave.phase, cmap='gray')
    plt.show()
