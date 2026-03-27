import numpy as np

from skimage.restoration import unwrap_phase

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

__all__ = ['ReconstructedWave', 'log_cmap']

class ReconstructedWave(object):
    """
    Container for reconstructed waves and their intensity and phase
    arrays.
    """
    def __init__(self, reconstructed_wave):
        self._reconstructed_wave = reconstructed_wave
        self._intensity_image = None
        self._phase_image = None
        self._phase_unwrap = None
        self._std_intensity = None
        self._std_phase = None

    @property
    def intensity(self):
        """
        Reconstructed intensity (`~numpy.ndarray`, real)
        """
        if self._intensity_image is None:
            self._intensity_image = np.abs(self._reconstructed_wave)
        return self._intensity_image

    @property
    def phase(self):
        """
        Reconstructed, wrapped phase (`~numpy.ndarray`, real)
        """
        if self._phase_image is None:
            self._phase_image = np.angle(self._reconstructed_wave)

        return self._phase_image

    @property
    def phase_unwrap(self):
        """
        Reconstructed, unwrapped phase (`~numpy.ndarray`, real)

        Phase unwrapping comes from `~skimage.restoration.unwrap_phase`.
        """
        if self._phase_unwrap is None:
            self._phase_unwrap = unwrap_phase(self.phase)

        return self._phase_unwrap

    @property
    def reconstructed_wave(self):
        """
        Reconstructed wave (`~numpy.ndarray`, complex)
        """
        return self._reconstructed_wave

    @property
    def std_intensity(self):
        """
        Standard deviation of reconstructed intensity
        """
        if self._std_intensity is None:
            self._std_intensity = np.std(self.intensity)

        return self._std_intensity

    @property
    def std_phase(self):
        """
        Standard deviation of reconstructed, unwrapped phase
        """
        if self._std_phase is None:
            self._std_phase = np.std(self.phase_unwrap)

        return self._std_phase


    def plot_all(self):
        """
        Plot intensity, wrapped phase, unwrapped phase
        and unwrapped phase in 3D.
        """
        kwargs = dict(cmap='gray')

        fig = plt.figure(figsize=(22,14.5))
        ax1 = fig.add_subplot(221)
        ax2 = fig.add_subplot(222)
        ax3 = fig.add_subplot(223)
        ax4 = fig.add_subplot(224, projection='3d')
        ax1.imshow(self.intensity, **kwargs)
        ax1.set(title='Intensity')
        ax2.imshow(self.phase, **kwargs)
        ax2.set(title='Wrapped phase')
        ax3.imshow(self.phase_unwrap, **kwargs)
        ax3.set(title='Unwrapped phase')
        X, Y = np.mgrid[0:self.reconstructed_wave.shape[0],
                        0:self.reconstructed_wave.shape[1]]
        ax4.plot_surface(X, Y, self.phase_unwrap)
        ax4.set(title='3D unwrapped phase')

        return fig


def log_cmap(img,):
    """
    Plot a logarithmic colormap of ``img``.
    """
    from matplotlib.colors import LogNorm
    plt.imshow(np.abs(img), norm=LogNorm(vmin=5))
    plt.colorbar()
