import numpy as np
import matplotlib.pyplot as plt
import os
import glob

from numpy.fft import fftshift as SHIFT

from hologram import Hologram
from cropping_tools import _bg_crop
from img_tools import *
from visual import log_cmap, ReconstructedWave
from utils import *

class Dataset(object):
    """
    """
    def __init__(self, fname, bgname, data_path='.', **kwargs):
        """
        """
        self.fname = fname
        self.bgname = bgname
        self.data_path = data_path

        # create list of files
        self.filelist = glob.glob(data_path+fname+'_*.tif')
        self.bglist = glob.glob(data_path+bgname+'_*.tif')
        self.filelist.sort()
        self.bglist.sort()

        # background image and first hologram as reference
        self.bg_img = _load_avg(self.bglist)
        holo, bg = _bg_crop(_load_image(self.filelist[0]), self.bg_img)
        self.reference = Hologram(holo, **kwargs)
        self.reference.set_background(bg, filter_bg=False)
        self.background = self.reference.background

        # some metadata for convenience
        self.hshape = self.reference.hologram.shape

        # peaks
        self.epeaks = []
        self.eradii = []
        self.xpeak, self.ypeak = self.hshape[0]//2, self.hshape[1]//2

        # masks
        self.hmask = np.ones(self.hshape)
        self.hmask[:self.hshape[0]//2,:] = 0
        self.excludemask = 1
        self.peakmask = 1
        self.fitting_mask = self.reference.fit_mask

        # reconstructions
        self.reconstructions = None
        self.reconstructions_compensated = None

    def analyze_peaks(self):
        """
        """
        # show Fourier spectrum
        apo = (self.reference.hologram / self.background) * self.reference.window
        ft = FFT(apo)
        print('Fourier transform of reference hologram:')
        log_cmap(ft)
        plt.show()

        # reset peaks
        self.epeaks = []
        self.eradii = []

        # find peaks
        Npeaks = int(input('Enter number of peaks to find: '))
        peaks = []
        self.excludemask = np.ones(self.hshape)
        for i in range(Npeaks):
            p = _find_peak_centroid(ft*self.hmask*self.excludemask,
                                    0)
            print('Peak found at y={}, x={}'.format(p[0],p[1]))
            plt.figure()
            log_cmap(ft)
            plt.plot(p[1],p[0], 'ro')
            plt.figure()
            plt.imshow(add_mode(apo, self.reference.n,
                                p[0], p[1], self.reference.dx))
            plt.title('Apodized reference hologram, mode corresponding to peak indicated')
            plt.show()
            eradius = int(input('Enter peak radius for exclusion (in px): '))
            self.excludemask *= exclude_peak(self.hshape,
                                                 p, eradius)
            exclude = input('Exclude peak (y/n)? ')
            if exclude is 'y':
                self.epeaks.append(p)
                self.eradii.append(eradius)
            if exclude is 'n':
                pradius = int(input('Enter radius for passing mask around peak (in px); for no pass, enter a negative value: '))
                if pradius > 0:
                    self.xpeak, self.ypeak = p
                    self.peakmask = elliptical_mask(self.hshape,
                                                    self.xpeak, self.ypeak,
                                                    [pradius,pradius])

        # recalculate peak excluding mask
        self.excludemask = np.ones(self.hshape)
        for j, p in enumerate(self.epeaks):
            self.excludemask *= exclude_peak(self.hshape,
                                             p, self.eradii[j])

        # output spectrum with user defined masking
        masked_ft = ft * self.hmask * self.excludemask * self.peakmask
        shifted_ft = np.roll(masked_ft,
                             [self.hshape[0]//2-self.xpeak,
                              self.hshape[1]//2-self.ypeak],
                             axis=(0,1))
        log_cmap(shifted_ft)
        plt.title('Masked and shifted Fourier spectrum')
        plt.savefig('spectrum_'+self.fname+'.png', dpi=300)
        plt.close()

    def reconstruct(self, propagation_distance, apply_DPM=False, fit_order=2, end=None):
        """
        """
        if end is None:
            end = len(self.filelist)
        G = self.reference.ft_impulse_resp_func(propagation_distance)
        complete_mask = self.hmask * self.excludemask * self.peakmask
        reconstructions = []
        if apply_DPM:
            reconstructions_compensated = []

        for j, f in enumerate(self.filelist[:end]):
            h, bg = _bg_crop(_load_image(f), self.bg_img)
            apo = (h / bg) * self.reference.window
            ft = FFT(apo)
            masked_ft = ft * complete_mask
            shifted_ft = np.roll(masked_ft,
                                 [self.hshape[0]//2-self.xpeak,
                                  self.hshape[1]//2-self.ypeak],
                                 axis=(0,1))
            psi = shifted_ft * G
            rec = SHIFT(IFFT(psi))
            reconstructions.append(rec)
            if not apply_DPM:
                print('{} of {} reconstructions done.'.format(j+1, end))
            else:
                dpm = self.reference.get_dpm(rec,
                                             self.fitting_mask,
                                             order=fit_order)
                ft = FFT(apo*dpm)
                masked_ft = ft * complete_mask
                shifted_ft = np.roll(masked_ft,
                                 [self.hshape[0]//2-self.xpeak,
                                  self.hshape[1]//2-self.ypeak],
                                 axis=(0,1))
                psi = shifted_ft * G
                rec = SHIFT(IFFT(psi))
                reconstructions_compensated.append(rec)
                print('{} of {} reconstructions done.'.format(j+1, end))


        self.reconstructions = reconstructions
        self.reconstructions_compensated = reconstructions_compensated
        self.write_metadata(propagation_distance, apply_DPM, fit_order)
        if apply_DPM:
            np.savetxt(self.fname+'_fitting_mask.gz', self.fitting_mask)
        np.savetxt(self.fname+'_complete-mask.gz', complete_mask)

    def save_recs(self):
        """
        """
        # create folders
        dirnames = [self.fname+'_intensity_recs',
                    self.fname+'_phase_recs']
        for d in dirnames:
            if os.path.exists(d):
                print(d+' already exists. Files within may be overwritten.')
                cont = input('Continue anyway (y/n)? ')
                if cont is 'n':
                    return
            else:
                os.makedirs(d)

        # save reconstructions
        for j, r in enumerate(self.reconstructions):
            wave = ReconstructedWave(r)
            plt.imsave(self.fname+'_intensity_recs/{:04d}.png'.format(j+1),
                       wave.intensity, cmap='gray')
            plt.imsave(self.fname+'_phase_recs/{:04d}.png'.format(j+1),
                       wave.phase, cmap='gray')
        for j, r in enumerate(self.reconstructions_compensated):
            wave = ReconstructedWave(r)
            plt.imsave(self.fname+'_intensity_recs/{:04d}_compensated.png'.format(j+1),
                       wave.intensity, cmap='gray')
            plt.imsave(self.fname+'_phase_recs/{:04d}_compensated.png'.format(j+1),
                       wave.phase, cmap='gray')


    def reconstruct_and_save(self, propagation_distance, apply_DPM=False,
                             fit_order=2, end=None, plot=False):
        """
        """
        # create folders
        dirnames = [self.fname+'_intensity_recs',
                    self.fname+'_phase_recs']
        for d in dirnames:
            if os.path.exists(d):
                print(d+' already exists. Files within may be overwritten.')
                cont = input('Continue anyway (y/n)? ')
                if cont is 'n':
                    return
            else:
                os.makedirs(d)

        if end is None:
            end = len(self.filelist)

        G = self.reference.ft_impulse_resp_func(propagation_distance)
        complete_mask = self.hmask * self.excludemask * self.peakmask
        self.write_metadata(propagation_distance, apply_DPM, fit_order)
        np.savetxt(self.fname+'_complete-mask.gz', complete_mask)
        if apply_DPM:
            np.savetxt(self.fname+'_fitting_mask.gz', self.fitting_mask)

        for j, f in enumerate(self.filelist[:end]):
            h, bg = _bg_crop(_load_image(f), self.bg_img)
            apo = (h / bg) * self.reference.window
            ft = FFT(apo)
            masked_ft = ft * complete_mask
            shifted_ft = np.roll(masked_ft,
                                 [self.hshape[0]//2-self.xpeak,
                                  self.hshape[1]//2-self.ypeak],
                                 axis=(0,1))
            psi = shifted_ft * G
            rec = SHIFT(IFFT(psi))
            wave = ReconstructedWave(rec)
            plt.imsave(self.fname+'_intensity_recs/{:04d}.png'.format(j+1),
                       wave.intensity, cmap='gray')
            plt.imsave(self.fname+'_phase_recs/{:04d}.png'.format(j+1),
                       wave.phase, cmap='gray')
            if not apply_DPM:
                print('{} of {} reconstructions done.'.format(j+1, end))
            else:
                dpm = self.reference.get_dpm(rec,
                                             self.fitting_mask,
                                             order=fit_order)
                if plot:
                    plt.imshow(np.angle(dpm), cmap='gray')
                    plt.show()
                ft = FFT(apo*dpm)
                masked_ft = ft * complete_mask
                shifted_ft = np.roll(masked_ft,
                                 [self.hshape[0]//2-self.xpeak,
                                  self.hshape[1]//2-self.ypeak],
                                 axis=(0,1))
                psi = shifted_ft * G
                rec = SHIFT(IFFT(psi))
                wave = ReconstructedWave(rec)
                print('{} of {} reconstructions done.'.format(j+1, end))
                plt.imsave(self.fname+'_intensity_recs/{:04d}_compensated.png'.format(j+1),
                       wave.intensity, cmap='gray')
                plt.imsave(self.fname+'_phase_recs/{:04d}_compensated.png'.format(j+1),
                       wave.phase, cmap='gray')

    def write_metadata(self, propagation_distance, apply_DPM, fit_order):
        """
        """
        h = self.reference
        with open('reconstruction_'+self.fname+'.log', 'w') as f:
            f.write('Reconstructions of files: '+self.data_path+self.fname+'_*.tif\n')
            f.write('Background files: '+self.data_path+self.bgname+'_*.tif\n')
            f.write('Wavelength: {} mm\n'.format(h.wavelength))
            f.write('Pixel sizes: dx = {} mm, dy = {} mm\n'.format(h.dx, h.dy))
            f.write('Propagation distance: {} mm\n'.format(propagation_distance))
            f.write('Alpha (window taper parameter): {}\n'.format(h.taper))
            f.write('Real image peak: x = {}, y = {}\n'.format(self.xpeak, self.ypeak))
            if apply_DPM:
                f.write('NPL of order {} fitted.'.format(fit_order))


if __name__ == '__main__':
    d = Dataset('011', 'bg3', data_path='/media/david/TOSHIBA EXT/dbantje/raw_data/july/10/')
    d.analyze_peaks()
    d.reconstruct(430)
    d.save_recs()
