import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt
import glob
import sys
import os
sys.path.append("../../pyMilne")
import MilneEddington as ME
from concurrent.futures import ProcessPoolExecutor, as_completed
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.time import Time
from sunpy.coordinates.utils import get_heliocentric_angle

#NOTES 5247.05 line geff~2.0 and 5250.21 line geff~3.0

def mu_angle(time, carr_longitude, carr_latitude):

    obstime = Time(time, scale="utc")

    carrington_lon = carr_longitude * u.deg
    carrington_lat = carr_latitude * u.deg

    coords_carrington = SkyCoord(
        lon=carrington_lon, 
        lat=carrington_lat, 
        obstime=obstime, 
        frame="heliographic_carrington", 
        observer="earth"  # Define el punto de vista del observador
    )

    # 3. Calcular el ángulo mu (cos(theta))
    # sunpy calcula internamente la posición respecto al observador al usar la función rspherical
    mu = np.cos(get_heliocentric_angle(coords_carrington))

    return mu.value

def process_fits_cube(fits_path, out_path, wavelength, lines, 
                      N_WORKERS=1, mu=1.0, initial_guess=None, psf=None):

    invertible_lines = {6301: 6301.4995, 6302: 6302.4931, 5247: 5247.0501, 5250: 5250.2086}
    spectral_width = {6301: 0.6, 6302: 0.4, 5247: 0.4, 5250: 0.4}
    
    with fits.open(fits_path, memmap=True) as hdul:
        data_cube = hdul[0].data  # Shape: (4, Ny, Nx, N_wvl)
        stokes_dim, ny, nx, n_wvl = data_cube.shape
        n_pixels = ny * nx
        reshaped_stokes_full = np.transpose(data_cube, (1, 2, 0, 3)).astype(np.float32)
        
        if data_cube.ndim == 4:
            if len(lines) == 2:
                reshaped_stokes = reshaped_stokes_full
                wavelength_line = wavelength
                
            elif len(lines) == 1:
                cw = invertible_lines[lines[0]]
                w1 = cw - spectral_width[lines[0]]/2
                w2 = cw + spectral_width[lines[0]]/2
                indx1 = np.argmin(np.abs(wavelength - w1))
                indx2 = np.argmin(np.abs(wavelength - w2))
                reshaped_stokes = reshaped_stokes_full[:,:,:,indx1:indx2]
                wavelength_line = wavelength[indx1:indx2]
        else:
            raise ValueError(f"Expected 4D array (Stokes, Y, X, Lambda), got {data_cube.ndim}D")

        if initial_guess is None:
            initial_guess = np.array([500., 1.0, 0.39, 0.1, 0.02, 30., 0.1, 0.2, 0.8], dtype=np.float32)
            initial_guess = np.tile(initial_guess, (ny, nx, 1))
        else:
            initial_guess = np.array(initial_guess, dtype=np.float32)
            initial_guess = np.tile(initial_guess, (ny, nx, 1))
            print(f"Initial guess shape: {initial_guess.shape}")

        regions_config = [[wavelength_line.astype(np.float32), psf]]

        me_inverter = ME.MilneEddington(
                regions=regions_config,
                lines=lines,
                anomalous=True, 
                dw_lines = 25,
                nthreads=N_WORKERS,          # ProcessPoolExecutor handles multi-core batching
                precision='float32'
            )

        inverted_model, syn , chi2 = me_inverter.invert_spatially_regularized(initial_guess, 
                                                                         obs=reshaped_stokes, 
                                                                         sig=3E-3, 
                                                                         mu=mu, 
                                                                         nIter=20, 
                                                                         chi2_thres=1.0)

        # Check output of the inversion
        if inverted_model is None:
            raise RuntimeError("Inversion failed, no output generated.")
        else:
            print(f"Inverted model shape: {inverted_model.shape}")
            print(f"Synthetic Stokes profiles shape: {syn.shape}")
            print(f"Chi-squared: {chi2}")

        # Ask the user if they want to save the results
        save_results = input("Do you want to save the inversion results to a FITS file? (y/n): ").strip().lower()
        if save_results != 'y':
            return

        # Save out to standard FITS format the inverted model and the synthetic Stokes profiles in a same file
        hdu = fits.PrimaryHDU(data=np.array(inverted_model))
        hdu.header['COMMENT'] = "pyMilne Milne-Eddington inversion parameters"
        hdu_syn = fits.ImageHDU(data=np.array(syn))
        hdu_wav = fits.ImageHDU(data=np.array(wavelength_line))
        hdu_syn.header['COMMENT'] = "Synthetic Stokes profiles from pyMilne inversion"
        hdul = fits.HDUList([hdu, hdu_syn, hdu_wav])
        hdul.writeto(out_path, overwrite=True)

        print("Inversion finished successfully for all pixels.")

if __name__ == "__main__":
    INPUT_FITS = input("Enter path to input FITS file: ")
    OUTPUT_FITS = input("Enter path to output FITS file: ")
    LINES_IN = input("Enter spectral line or lines to invert (e.g., 6301, 6302, 5247, 5250): ")
    LINES = [int(line.strip()) for line in LINES_IN.split(',')]

    HEADER = fits.open(INPUT_FITS)[1].header

    CARR_LONGITUDE = HEADER.get('LONGCARR', 150.0)
    CARR_LATITUDE = HEADER.get('LATITUD', 25.0)
    OBS_TIME = HEADER.get('DATE-OBS', "2026-09-15T12:00:00")

    mu = mu_angle(OBS_TIME, CARR_LONGITUDE, CARR_LATITUDE)
    print(f"Mu angle: {mu}")

    # Calibrated wavelength axis in Ångströms
    WVL_nm = fits.open(INPUT_FITS)[1].data
    WVL_A = (WVL_nm * 10).astype(np.float32)
    
    N_WORKERS = max(1, os.cpu_count() - 2)
    BATCH_SIZE = 500

    m_in = np.array([500., 1.0, 0.39, 0.1, 0.02, 30., 0.1, 0.2, 0.8], dtype=np.float32)

    process_fits_cube(
        INPUT_FITS, 
        OUTPUT_FITS, 
        WVL_A, 
        LINES, 
        N_WORKERS=N_WORKERS,
        mu=mu,
        initial_guess=m_in
    )
