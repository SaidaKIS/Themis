import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from astropy.io import fits
import os
from mpl_toolkits.axes_grid1 import make_axes_locatable
import sys
from copy import copy
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, Cursor
import glob
from matplotlib.widgets import Button

c=2.99e8 #speed of light in m/s

plt.rcParams.update({'font.size': 8})

def wl2v(lam, b_w):
    b_loc_wl_m=b_w*1.0E-10 #m
    lam_m=lam*1.0E-10 #m
    a=-(lam_m-b_loc_wl_m)
    b=a/lam_m
    v = (b*c)/1000 #km/s
    return v

def v2wl(lam, v):
    lam_m=lam*1.0E-10
    b=(v*1000)/c
    a = b * lam_m
    b_loc_wl_m = a + lam_m
    b_w = b_loc_wl_m/1.0E-10
    return b_w

class spect_check():
    """Tool for spectral inspection
    Parameters:
    1. cube_obs: Spectropolarimetric observations (Stokes vector, H, W, Wavelenght)
    """
    def __init__(self, cube_obs, header_pos, filename, contour_image=None, levels=None, sit_stare=False):

        self.cube_obs = np.array(cube_obs)
        self.stokes_fov_avg = np.nanmean(self.cube_obs, axis=(1,2))
        self.cube_shape = self.cube_obs.shape
        self.bg_map = self.cube_obs[0,:,:,0]
        self.contour_image = contour_image
        self.levels = levels
        self.filename = filename

        if sit_stare == False:
            self.slit_scale=header_pos["CDELT2"]
            self.scan_scale=header_pos["STEP_X"]
        else:
            self.slit_scale=1
            self.scan_scale=1
        
    
    def set_parameters(self, scan_pos, lam=None, cont_value=1):
        self.scan_pos = scan_pos
        self.lam = lam
        self.cont = cont_value

        scale_x = self.scan_scale  
        scale_y = self.slit_scale
        xmin, ymin = 0.0, 0.0  # Starting coordinates

        self.ny, self.nx = self.bg_map.shape
        self.extent_plot = [xmin, xmin + self.nx * scale_x, ymin, ymin + self.ny * scale_y]
        self.wl=np.array(self.scan_pos)

    def inspect(self, cmap_context='gray'):
        self.cmap_bg = cmap_context
        
        if self.cube_shape[0] == 4:
            self.fig = plt.figure(figsize=(15,10))
            spec = gridspec.GridSpec(ncols=2, nrows=4, figure=self.fig)
            self.ax0 = self.fig.add_subplot(spec[0:4, 0:1])
            self.ax1 = self.fig.add_subplot(spec[0, 1])
            self.ax2 = self.fig.add_subplot(spec[1, 1])
            self.ax3 = self.fig.add_subplot(spec[2, 1])
            self.ax4 = self.fig.add_subplot(spec[3, 1])

            self.p1 = self.ax0.imshow(self.bg_map, origin='lower', cmap=self.cmap_bg, aspect='equal', extent=self.extent_plot)
            divider = make_axes_locatable(self.ax0)
            cax1 = divider.append_axes('right', size='5%', pad="1%")
            self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
            self.ax0.set_xlabel("Scan (arcsec)")
            self.ax0.set_ylabel("Slit (arcsec)")

            self.ax1.plot(self.wl, self.stokes_fov_avg[0]/self.cont, color='orange', label='Mean')
            self.ax2.plot(self.wl, self.stokes_fov_avg[1]/self.cont, color='orange', label='Mean')
            self.ax3.plot(self.wl, self.stokes_fov_avg[2]/self.cont, color='orange', label='Mean')
            self.ax4.plot(self.wl, self.stokes_fov_avg[3]/self.cont, color='orange', label='Mean')

            self.line_obs1, = self.ax1.plot([], [], color='black', label='Observed')
            self.line_obs2, = self.ax2.plot([], [], color='black', label='Observed')
            self.line_obs3, = self.ax3.plot([], [], color='black', label='Observed')
            self.line_obs4, = self.ax4.plot([], [], color='black', label='Observed')

            self.ax2.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
            self.ax3.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
            self.ax4.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
            self.ax2.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
            self.ax3.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
            self.ax4.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')

            self.ax1.set_ylabel(r'$I/I_c$')
            self.ax2.set_ylabel(r'$U/I_c$')
            self.ax3.set_ylabel(r'$Q/I_c$')
            self.ax4.set_ylabel(r'$V/I_c$')
            self.ax4.set_xlabel('Wavelength [Å]')
            self.ax1.legend()
            self.ax2.legend()
            self.ax3.legend()
            self.ax4.legend()
            self.ax1.grid()
            self.ax2.grid()
            self.ax3.grid()
            self.ax4.grid()

            self.ax1.set_ylim([0.0,1.1])
            self.ax2.set_ylim([-0.05,0.05])
            self.ax3.set_ylim([-0.05,0.05])
            self.ax4.set_ylim([-0.1,0.1])

            self.ax1.set_xlim([self.wl[0],self.wl[-1]])
            self.ax2.set_xlim([self.wl[0],self.wl[-1]])
            self.ax3.set_xlim([self.wl[0],self.wl[-1]])
            self.ax4.set_xlim([self.wl[0],self.wl[-1]])

            filename_str = self.filename.split("/")[-1]
            self.fig.suptitle(f"File: {filename_str}")

            self.cursor1 = Cursor(self.ax0, horizOn = True, vertOn = True, color = 'red',linewidth = '0.5')
            self.cid1= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing1)

            self.cursor2 = Cursor(self.ax1, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
            self.cid2= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing2)

            self.cursor3 = Cursor(self.ax2, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
            self.cid3= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing3)

            self.cursor4 = Cursor(self.ax3, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
            self.cid4= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing4)

            self.cursor5 = Cursor(self.ax4, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
            self.cid5= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing5)

            plt.show()
        
        elif self.cube_shape[0] == 1:
            self.fig = plt.figure(figsize=(15,10))
            spec = gridspec.GridSpec(ncols=2, nrows=1, figure=self.fig)
            self.ax0 = self.fig.add_subplot(spec[0, 0])
            self.ax1 = self.fig.add_subplot(spec[0, 1])

            self.p1 = self.ax0.imshow(self.bg_map, origin='lower', cmap=self.cmap_bg, aspect='equal', extent=self.extent_plot)
            divider = make_axes_locatable(self.ax0)
            cax1 = divider.append_axes('right', size='5%', pad="1%")
            self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
            self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
            self.ax0.set_xlabel("Scan (arcsec)")
            self.ax0.set_ylabel("Slit (arcsec)")

            self.ax1.plot(self.wl, self.stokes_fov_avg[0]/self.cont, color='orange', label='Mean')

            self.line_obs1, = self.ax1.plot([], [], color='black', label='Observed')

            self.ax1.set_ylabel(r'$I/I_c$')
            self.ax1.set_xlabel(r'Wavelength [Å]')

            self.ax1.legend()
                        
            self.ax1.set_ylim([0.0,1.5])
                        
            self.ax1.set_xlim([self.wl[0],self.wl[-1]])

            filename_str = self.filename.split("/")[-1]
            self.fig.suptitle(f"File: {filename_str}")
                        
            self.cursor1 = Cursor(self.ax0, horizOn = True, vertOn = True, color = 'red',linewidth = '0.5')
            self.cid1= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing1)
            
            self.cursor2 = Cursor(self.ax1, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
            self.cid2= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing2)

            plt.show()
        
    def pointing1(self, event):
        if event.inaxes == self.ax0 and event.xdata is not None:
            xmin, xmax = self.ax0.get_xlim()
            ymin, ymax = self.ax0.get_ylim()

            x1 = int((event.xdata - xmin) / (xmax - xmin) * self.nx)
            y1 = int((event.ydata - ymin) / (ymax - ymin) * self.ny)
        
            # Array bound safety
            if 0 <= y1 < self.cube_shape[1] and 0 <= x1 < self.cube_shape[2]:
                if self.cube_shape[0] == 4:
                    # Overwrites line data instantly without touching axes formatting or cursors
                    self.line_obs1.set_data(self.wl, self.cube_obs[0, y1, x1, :])
                    self.line_obs2.set_data(self.wl, self.cube_obs[1, y1, x1, :])
                    self.line_obs3.set_data(self.wl, self.cube_obs[2, y1, x1, :])
                    self.line_obs4.set_data(self.wl, self.cube_obs[3, y1, x1, :])
                elif self.cube_shape[0] == 1:
                    self.line_obs1.set_data(self.wl, self.cube_obs[0, y1, x1, :])

        self.fig.canvas.draw_idle()
    
    def pointing2(self, event):
        if event.inaxes == self.ax1 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[0, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()
    
    def pointing3(self, event):
        if event.inaxes == self.ax2 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[1, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()
    
    def pointing4(self, event):
        if event.inaxes == self.ax3 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[2, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()
    
    def pointing5(self, event):
        if event.inaxes == self.ax4 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[3, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()

class spect_inv_check():

    """Tool for spectral inspection including the pyMilne inversion results
        Parameters:
        1. cube_obs: Spectropolarimetric observations (Stokes vector, H, W, Wavelenght)
        2. cube_inv: Profile fits from inversion results (Stokes vector, H, W, Wavelenght)
    """

    def __init__(self, cube_obs, header_pos, filename, cube_inv=False, inv_models=False, contour_image=None, levels=None):

        self.cube_obs = np.array(cube_obs)
        self.stokes_fov_avg = np.nanmean(self.cube_obs, axis=(1,2))
        self.cube_shape = self.cube_obs.shape
        self.bg_map = self.cube_obs[0,:,:,0]
        self.contour_image = contour_image
        self.levels = levels
        self.filename = filename
        self.slit_scale=header_pos["CDELT2"]
        self.scan_scale=header_pos["STEP_X"]

        if isinstance(cube_inv, bool) == False:
            print(cube_inv.shape)
            self.cube_inv = np.transpose(cube_inv[0], (2, 0, 1, 3))
        else:
            self.cube_inv = False

        if isinstance(inv_models, bool) == False:
            self.inv_models = np.array(inv_models)
    
    def set_parameters(self, scan_pos, scan_pos_inv, lam=None, cont_value=1, pix_size=(1,1)):
        self.scan_pos = scan_pos
        self.scan_pos_inv = scan_pos_inv
        self.lam = lam
        self.pix_size = pix_size
        self.cont = cont_value

        scale_x = self.scan_scale  
        scale_y = self.slit_scale
        xmin, ymin = 0.0, 0.0  # Starting coordinates

        self.ny, self.nx = self.bg_map.shape
        self.extent_plot = [xmin, xmin + self.nx * scale_x, ymin, ymin + self.ny * scale_y]
        self.wl=np.array(self.scan_pos)
        self.wl_inv = np.array(self.scan_pos_inv)

    def inspect(self, chi=False, cmap_context='gray'):
        self.cmap_bg = cmap_context
        self.fig = plt.figure(figsize=(15,10))
        spec = gridspec.GridSpec(ncols=2, nrows=4, figure=self.fig)
        self.ax0 = self.fig.add_subplot(spec[0:4, 0:1])
        self.ax1 = self.fig.add_subplot(spec[0, 1])
        self.ax2 = self.fig.add_subplot(spec[1, 1])
        self.ax3 = self.fig.add_subplot(spec[2, 1])
        self.ax4 = self.fig.add_subplot(spec[3, 1])

        if chi != True: 
            self.p1 = self.ax0.imshow(self.bg_map, origin='lower', cmap=self.cmap_bg, aspect='equal', extent=self.extent_plot)
            divider = make_axes_locatable(self.ax0)
            cax1 = divider.append_axes('right', size='5%', pad="1%")
            self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
            self.ax0.set_xlabel("Scan (arcsec)")
            self.ax0.set_ylabel("Slit (arcsec)")
        else:
            self.chi_calculation_full()
            self.p1 = self.ax0.imshow(self.chi_cube_full, origin='lower', aspect='equal', extent=self.extent_plot)
            divider = make_axes_locatable(self.ax0)
            cax1 = divider.append_axes('right', size='5%', pad="1%")
            self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
            self.ax0.set_xlabel("Scan (arcsec)")
            self.ax0.set_ylabel("Slit (arcsec)")

        self.p1 = self.ax0.imshow(self.bg_map, origin='lower', cmap=self.cmap_bg, aspect='equal', extent=self.extent_plot)
        divider = make_axes_locatable(self.ax0)
        cax1 = divider.append_axes('right', size='5%', pad="1%")
        self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
        self.ax0.set_xlabel("Scan (arcsec)")
        self.ax0.set_ylabel("Slit (arcsec)")

        self.ax1.plot(self.wl, self.stokes_fov_avg[0]/self.cont, color='orange', label='Mean')
        self.ax2.plot(self.wl, self.stokes_fov_avg[1]/self.cont, color='orange', label='Mean')
        self.ax3.plot(self.wl, self.stokes_fov_avg[2]/self.cont, color='orange', label='Mean')
        self.ax4.plot(self.wl, self.stokes_fov_avg[3]/self.cont, color='orange', label='Mean')

        self.line_obs1, = self.ax1.plot([], [], color='black', label='Observed')
        self.line_obs2, = self.ax2.plot([], [], color='black', label='Observed')
        self.line_obs3, = self.ax3.plot([], [], color='black', label='Observed')
        self.line_obs4, = self.ax4.plot([], [], color='black', label='Observed')
        self.line_syn1, = self.ax1.plot([], [], color='blue', label='Syntetic - Inv')
        self.line_syn2, = self.ax2.plot([], [], color='blue', label='Syntetic - Inv')
        self.line_syn3, = self.ax3.plot([], [], color='blue', label='Syntetic - Inv')
        self.line_syn4, = self.ax4.plot([], [], color='blue', label='Syntetic - Inv')

        self.ax2.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax3.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax4.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax2.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax3.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax4.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax1.set_ylabel(r'$I/I_c$')
        self.ax2.set_ylabel(r'$U/I_c$')
        self.ax3.set_ylabel(r'$Q/I_c$')
        self.ax4.set_ylabel(r'$V/I_c$')
        self.ax4.set_xlabel('Wavelength [Å]')
        self.ax1.legend()
        self.ax2.legend()
        self.ax3.legend()
        self.ax4.legend()
        self.ax1.grid()
        self.ax2.grid()
        self.ax3.grid()
        self.ax4.grid()
        self.ax1.set_ylim([0.0,1.1])
        self.ax2.set_ylim([-0.05,0.05])
        self.ax3.set_ylim([-0.05,0.05])
        self.ax4.set_ylim([-0.1,0.1])
        self.ax1.set_xlim([self.wl[0],self.wl[-1]])
        self.ax2.set_xlim([self.wl[0],self.wl[-1]])
        self.ax3.set_xlim([self.wl[0],self.wl[-1]])
        self.ax4.set_xlim([self.wl[0],self.wl[-1]])

        filename_str = self.filename.split("/")[-1]
        self.fig.suptitle(f"File: {filename_str}")

        self.cursor1 = Cursor(self.ax0, horizOn = True, vertOn = True, color = 'red',linewidth = '0.5')
        self.cid1= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing1)
        self.cursor2 = Cursor(self.ax1, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
        self.cid2= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing2)
        self.cursor3 = Cursor(self.ax2, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
        self.cid3= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing3)
        self.cursor4 = Cursor(self.ax3, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
        self.cid4= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing4)
        self.cursor5 = Cursor(self.ax4, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
        self.cid5= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing5)
        plt.show()
       
    def pointing1(self, event):
        if event.inaxes == self.ax0 and event.xdata is not None:
            xmin, xmax = self.ax0.get_xlim()
            ymin, ymax = self.ax0.get_ylim()

            x1 = int((event.xdata - xmin) / (xmax - xmin) * self.nx)
            y1 = int((event.ydata - ymin) / (ymax - ymin) * self.ny)
        
            # Array bound safety
            if 0 <= y1 < self.cube_shape[1] and 0 <= x1 < self.cube_shape[2]:
                self.line_obs1.set_data(self.wl, self.cube_obs[0, y1, x1, :])
                self.line_obs2.set_data(self.wl, self.cube_obs[1, y1, x1, :])
                self.line_obs3.set_data(self.wl, self.cube_obs[2, y1, x1, :])
                self.line_obs4.set_data(self.wl, self.cube_obs[3, y1, x1, :])
                self.line_syn1.set_data(self.wl_inv, self.cube_inv[0, y1, x1, :])
                self.line_syn2.set_data(self.wl_inv, self.cube_inv[1, y1, x1, :])
                self.line_syn3.set_data(self.wl_inv, self.cube_inv[2, y1, x1, :])
                self.line_syn4.set_data(self.wl_inv, self.cube_inv[3, y1, x1, :])

        self.fig.canvas.draw_idle()
    
    def pointing2(self, event):
        if event.inaxes == self.ax1 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[0, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()
    
    def pointing3(self, event):
        if event.inaxes == self.ax2 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[1, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()
    
    def pointing4(self, event):
        if event.inaxes == self.ax3 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[2, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()
    
    def pointing5(self, event):
        if event.inaxes == self.ax4 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[3, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()

    def chi_calculation_full(self, weights=[1, 1, 1, 1], error=[3e-3, 3e-3, 3e-3, 3e-3]):
        self.weights = weights
        self.error = error
        #calculate chi-square cube considering the weights and errors per stokes parameter
        self.chi_cube_full = np.zeros((self.cube_obs.shape[1], self.cube_obs.shape[2]))
        lm = 4*self.wl.shape[0] - 9 # Constant - degree freedom VFISV case
        for stk in range(4):
            for i in range(self.cube_obs.shape[1]):
                for j in range(self.cube_obs.shape[2]):
                    if np.isnan(self.cube_obs[stk, i, j, :]).all() or np.isnan(self.cube_inv[stk, i, j, :]).all():
                        self.chi_cube_full[i, j] = np.nan
                    else:
                        self.chi_cube_full[i, j] += np.nansum(((self.cube_obs[stk, i, j, :] - self.cube_inv[stk, i, j, :])**2) * (self.weights[stk] / self.error[stk])**2)
        self.chi_cube_full /= lm    

    def chi_calculation_specific(self, line, width=1, weights=[1, 1, 1, 1], error=[3e-3, 3e-3, 3e-3, 3e-3]):
        self.line = line
        self.width = width
        self.line_0 = line - width / 2
        self.line_1 = line + width / 2
        self.wvl_range = np.where((self.wl >= self.line_0) & (self.wl <= self.line_1))[0]
        lm = 4*self.wvl_range.shape[0] - 9 # Constant - degree freedom VFISV case
        self.cube_obs_partial = self.cube_obs[:, :, :, self.wvl_range]
        self.cube_inv_partial = self.cube_inv[:, :, :, self.wvl_range]
        #Ask the user if they want to plot the observed and syntetic profiles for a specific pixel
        plot_profiles = input("Do you want to plot the observed and syntetic profiles for a specific pixel? (y/n): ")
        if plot_profiles.lower() == 'y':    
            plt.figure(figsize=(10, 8))
            plt.subplot(2, 2, 1)
            plt.plot(self.wl[self.wvl_range], self.cube_obs_partial[0, 50, 50, :], color='black', label='Observed')
            plt.plot(self.wl[self.wvl_range], self.cube_inv_partial[0, 50, 50, :], color='blue', label='Syntetic - Inv')
            plt.title('Stokes I')
            plt.xlabel('Wavelength [Å]')
            plt.ylabel('Intensity')
            plt.legend()
            plt.subplot(2, 2, 2)
            plt.plot(self.wl[self.wvl_range], self.cube_obs_partial[1, 50, 50, :], color='black', label='Observed')
            plt.plot(self.wl[self.wvl_range], self.cube_inv_partial[1, 50, 50, :], color='blue', label='Syntetic - Inv')
            plt.title('Stokes Q')
            plt.xlabel('Wavelength [Å]')
            plt.ylabel('Intensity')
            plt.legend()
            plt.subplot(2, 2, 3)
            plt.plot(self.wl[self.wvl_range], self.cube_obs_partial[2, 50, 50, :], color='black', label='Observed')
            plt.plot(self.wl[self.wvl_range], self.cube_inv_partial[2, 50, 50, :], color='blue', label='Syntetic - Inv')
            plt.title('Stokes U')
            plt.xlabel('Wavelength [Å]')
            plt.ylabel('Intensity')
            plt.legend()
            plt.subplot(2, 2, 4)
            plt.plot(self.wl[self.wvl_range], self.cube_obs_partial[3, 50, 50, :], color='black', label='Observed')
            plt.plot(self.wl[self.wvl_range], self.cube_inv_partial[3, 50, 50, :], color='blue', label='Syntetic - Inv')
            plt.title('Stokes V')
            plt.xlabel('Wavelength [Å]')
            plt.ylabel('Intensity')
            plt.legend()
            plt.tight_layout()
            plt.show()          
        #calculate chi-square cube considering the weights and errors per stokes parameter
        self.chi_cube = np.zeros((self.cube_obs_partial.shape[1], self.cube_obs_partial.shape[2]))
        for stk in range(4):
            for i in range(self.cube_obs_partial.shape[1]):
                for j in range(self.cube_obs_partial.shape[2]):
                    if np.isnan(self.cube_obs_partial[stk, i, j, :]).all() or np.isnan(self.cube_inv_partial[stk, i, j, :]).all():
                        self.chi_cube[i, j] = np.nan
                    else:
                        self.chi_cube[i, j] += np.nansum(((self.cube_obs_partial[stk, i, j, :] - self.cube_inv_partial[stk, i, j, :])**2) * (weights[stk] / error[stk])**2)
        self.chi_cube = self.chi_cube/lm
        #plot the chi-square cube
        plt.figure(figsize=(10, 8))
        plt.imshow(self.chi_cube.T, origin='lower', cmap='viridis', aspect='auto', vmin=0, vmax=50)
        plt.colorbar(label='Chi-square')
        plt.title(f'Chi-square map for line {self.line} Å')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.show()

    def check_infered_model(self, Bl_lims=[-800,800], Bt_lims=[800,0], vlos_lims=[-6,6]):
        #Plot Longitudinal Magnetic Field, Transversal Magnetic Field and LOS Velocity from the inversion results
        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        B_long = self.inv_models[0, :, :, 0]*np.cos(self.inv_models[0, :, :, 1])
        B_tran = self.inv_models[0, :, :, 0]*np.sin(self.inv_models[0, :, :, 1])
        plt.imshow(-B_long, origin='lower', cmap='RdBu_r', vmin=Bl_lims[0], vmax=Bl_lims[1], aspect='equal', extent=self.extent_plot)
        plt.colorbar(label='B_long [G]')
        plt.title('Longitudinal Magnetic Field')
        plt.subplot(1, 3, 2)
        plt.imshow(B_tran, origin='lower', cmap='gray', vmin=Bt_lims[0], vmax=Bt_lims[1], aspect='equal', extent=self.extent_plot)
        plt.colorbar(label='B_trans [G]')
        plt.title('Transversal Magnetic Field')
        plt.subplot(1, 3, 3)
        plt.imshow(self.inv_models[0, :, :, 3], origin='lower', cmap='seismic', vmin=vlos_lims[0], vmax=vlos_lims[1], aspect='equal', extent=self.extent_plot)
        plt.colorbar(label='LOS Velocity [km/s]')
        plt.title('LOS Velocity')
        plt.tight_layout()
        plt.show()

class spect_check_files():
    """Tool for spectral inspection with file browsing (Next/Previous buttons)
        Parameters:
        1. files: List of FITS file paths containing spectropolarimetric
        observations
    """
    
    def __init__(self, files, contour_image=None, levels=None):
        self.files = files
        self.index = 0
        self.contour_image = contour_image
        self.levels = levels

        self.cont = 1.0
        self.lam = None
        self.cursors = []
        self.wavelength_vlines = []

        self.wavelength_shifts = {}  # Store manual wavelength shifts per file index
        self.wavelength_locked = False  # Lock state for wavelength inspection
        self.wl_ind = 0
        self.ax_fix = 0

    def load_current_cube(self):
        with fits.open(self.files[self.index]) as hdul:
            self.cube_obs = np.array(hdul[0].data)
            self.scan_pos = hdul[1].data
            self.header_pos = hdul[0].header
        self.stokes_fov_avg = np.nanmean(self.cube_obs, axis=(1,2))
        self.cube_shape = self.cube_obs.shape
        self.bg_map = self.cube_obs[0,:,:,0]

        self.slit_scale=self.header_pos["CDELT2"]
        self.scan_scale=self.header_pos["STEP_X"] 
    
    def set_parameters(self):
        self.load_current_cube()

        scale_x = self.scan_scale  
        scale_y = self.slit_scale
        xmin, ymin = 0.0, 0.0  # Starting coordinates

        self.ny, self.nx = self.bg_map.shape
        self.extent_plot = [xmin, xmin + self.nx * scale_x, ymin, ymin + self.ny * scale_y]
        self.wl=np.array(self.scan_pos)

    def inspect(self, cmap_context='gray'):
        self.cmap_bg = cmap_context
        plt.close('all')
        self.fig = plt.figure(figsize=(15, 10))
        plt.subplots_adjust(bottom=0.15)
        
        if self.cube_shape[0] == 4:
            spec = gridspec.GridSpec(ncols=2, nrows=4, figure=self.fig)
            self.ax0 = self.fig.add_subplot(spec[0:4, 0:1])
            self.ax1 = self.fig.add_subplot(spec[0, 1])
            self.ax2 = self.fig.add_subplot(spec[1, 1])
            self.ax3 = self.fig.add_subplot(spec[2, 1])
            self.ax4 = self.fig.add_subplot(spec[3, 1])

            self.p1 = self.ax0.imshow(self.bg_map, origin='lower', cmap=self.cmap_bg, aspect='equal', extent=self.extent_plot)
            divider = make_axes_locatable(self.ax0)
            cax1 = divider.append_axes('right', size='5%', pad="1%")
            self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
            self.ax0.set_xlabel("Scan (arcsec)")
            self.ax0.set_ylabel("Slit (arcsec)")

            self.line_mean1, =self.ax1.plot(self.wl, self.stokes_fov_avg[0]/self.cont, color='orange', label='Mean')
            self.line_mean2, =self.ax2.plot(self.wl, self.stokes_fov_avg[1]/self.cont, color='orange', label='Mean')
            self.line_mean3, =self.ax3.plot(self.wl, self.stokes_fov_avg[2]/self.cont, color='orange', label='Mean')
            self.line_mean4, =self.ax4.plot(self.wl, self.stokes_fov_avg[3]/self.cont, color='orange', label='Mean')

            self.line_obs1, = self.ax1.plot([], [], color='black', label='Observed')
            self.line_obs2, = self.ax2.plot([], [], color='black', label='Observed')
            self.line_obs3, = self.ax3.plot([], [], color='black', label='Observed')
            self.line_obs4, = self.ax4.plot([], [], color='black', label='Observed')

            self.ax2.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
            self.ax3.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
            self.ax4.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
            self.ax2.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
            self.ax3.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
            self.ax4.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')

            self.ax1.set_ylabel(r'$I/I_c$')
            self.ax2.set_ylabel(r'$U/I_c$')
            self.ax3.set_ylabel(r'$Q/I_c$')
            self.ax4.set_ylabel(r'$V/I_c$')
            self.ax4.set_xlabel('Wavelength [Å]')
            self.ax1.legend()
            self.ax2.legend()
            self.ax3.legend()
            self.ax4.legend()
            self.ax1.grid(True)
            self.ax2.grid(True)
            self.ax3.grid(True)
            self.ax4.grid(True)

            for ax in [self.ax1,self.ax2,self.ax3,self.ax4]:
                # Add vertical wavelength tracking line
                vline = ax.axvline(self.wl[0], color='blue', linestyle=':', alpha=0.7, label='Current wl')
                self.wavelength_vlines.append(vline)

            self.ax1.set_ylim([0.0,1.1])
            self.ax2.set_ylim([-0.05,0.05])
            self.ax3.set_ylim([-0.05,0.05])
            self.ax4.set_ylim([-0.1,0.1])

            self.ax1.set_xlim([self.wl[0],self.wl[-1]])
            self.ax2.set_xlim([self.wl[0],self.wl[-1]])
            self.ax3.set_xlim([self.wl[0],self.wl[-1]])
            self.ax4.set_xlim([self.wl[0],self.wl[-1]])

            self.cursor1 = Cursor(self.ax0, horizOn = True, vertOn = True, color = 'red',linewidth = '0.5')
            self.cid1= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing1)

            self.cursor2 = Cursor(self.ax1, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
            self.cid2= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing2)

            self.cursor3 = Cursor(self.ax2, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
            self.cid3= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing3)

            self.cursor4 = Cursor(self.ax3, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
            self.cid4= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing4)

            self.cursor5 = Cursor(self.ax4, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
            self.cid5= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing5)

            self.cid6 = self.fig.canvas.mpl_connect("button_press_event", self.on_spectral_click)
        
        elif self.cube_shape[0] == 1:
            spec = gridspec.GridSpec(ncols=2, nrows=1, figure=self.fig)
            self.ax0 = self.fig.add_subplot(spec[0, 0])
            self.ax1 = self.fig.add_subplot(spec[0, 1])

            self.p1 = self.ax0.imshow(self.bg_map, origin='lower', cmap=self.cmap_bg, aspect='equal', extent=self.extent_plot)
            divider = make_axes_locatable(self.ax0)
            cax1 = divider.append_axes('right', size='5%', pad="1%")
            self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
            self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
            self.ax0.set_xlabel("Scan (arcsec)")
            self.ax0.set_ylabel("Slit (arcsec)")

            self.line_mean1, = self.ax1.plot(self.wl, self.stokes_fov_avg[0]/self.cont, color='orange', label='Mean')

            self.line_obs1, = self.ax1.plot([], [], color='black', label='Observed')

            vline = self.ax1.axvline(self.wl[0], color='blue', linestyle=':', alpha=0.7, label='Current wl')
            self.wavelength_vlines.append(vline)

            self.ax1.set_ylabel(r'$I/I_c$')
            self.ax1.set_xlabel(r'Wavelength [Å]')

            self.ax1.legend()
                        
            self.ax1.set_ylim([0.0,1.5])
                        
            self.ax1.set_xlim([self.wl[0],self.wl[-1]])
                        
            self.cursor1 = Cursor(self.ax0, horizOn = True, vertOn = True, color = 'red',linewidth = '0.5')
            self.cid1= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing1)
            
            self.cursor2 = Cursor(self.ax1, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
            self.cid2= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing2)

            self.cid6 = self.fig.canvas.mpl_connect("button_press_event", self.on_spectral_click)

        # Add Previous and Next buttons
        ax_prev = plt.axes([0.15, 0.03, 0.10, 0.05])
        ax_next = plt.axes([0.33, 0.03, 0.10, 0.05])
        self.btn_prev = Button(ax_prev, "Previous")
        self.btn_prev.on_clicked(self.prev_file)
        self.btn_next = Button(ax_next, "Next")
        self.btn_next.on_clicked(self.next_file)

        self.update_title()
        plt.show()

    def update_title(self):
        filename = self.files[self.index].split("/")[-1]
        self.fig.suptitle(f"File [{self.index+1}/{len(self.files)}]: {filename}")

    def update_wavelength_indicator(self, wl_val):
        """Helper to update vertical lines across all spectral axes."""
        for vline in self.wavelength_vlines:
            vline.set_xdata([wl_val, wl_val])

    def on_spectral_click(self, event):
        """Right-click (button 3) unlocks wavelength; Left-click (button 1) locks wavelength inspection."""
        if self.cube_shape[0] == 4:
            self.spectral_axes = [self.ax1,self.ax2,self.ax3,self.ax4]    
        if self.cube_shape[0] == 1:
            self.spectral_axes = [self.ax1]

        if event.inaxes in self.spectral_axes and event.xdata is not None:
            if event.button == 1:  # Left-click
                self.wavelength_locked = True
                wl = event.xdata
                wl_ind = np.argmin(np.abs(self.wl - wl))
                
                stk_idx = self.spectral_axes.index(event.inaxes)
                img_data = self.cube_obs[stk_idx, :, :, wl_ind]    
                self.p1.set_data(img_data)
                vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
                self.p1.set_clim(vmin=vmin, vmax=vmax)
                
                self.update_wavelength_indicator(self.wl[wl_ind])
                self.wl_ind = wl_ind
                self.ax_fix = stk_idx
                self.fig.canvas.draw_idle()
                print(f">>> Wavelength LOCKED at {self.wl[wl_ind]:.3f} Å")
                    
            elif event.button == 3:  # Right-click
                self.wavelength_locked = False
                self.wl_ind = 0
                self.ax_fix = 0
                print(">>> Wavelength UNLOCKED (free to move).")

    def update_display(self):
        self.load_current_cube()
        self.ny, self.nx = self.bg_map.shape
        
        if self.wl_ind != 0:
            img_data = self.cube_obs[self.ax_fix, :, :, self.wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)
            
        else:
            self.p1.set_data(self.bg_map)
            vmin, vmax = np.nanmin(self.bg_map), np.nanmax(self.bg_map)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        if self.cube_shape[0] == 4:
            self.line_mean1.set_data(self.wl, self.stokes_fov_avg[0] / self.cont)
            self.line_mean2.set_data(self.wl, self.stokes_fov_avg[1] / self.cont)
            self.line_mean3.set_data(self.wl, self.stokes_fov_avg[2] / self.cont)
            self.line_mean4.set_data(self.wl, self.stokes_fov_avg[3] / self.cont)
            for line in [self.line_obs1,self.line_obs2,self.line_obs3,self.line_obs4]:
                line.set_data([], [])
        elif self.cube_shape[0] == 1:
            self.line_mean1.set_data(self.wl, self.stokes_fov_avg[0] / self.cont)
            self.line_obs1.set_data([], [])

        self.update_title()
        self.fig.canvas.draw_idle()

    def next_file(self, event):
        self.index = (self.index + 1) % len(self.files)
        self.update_display()

    def prev_file(self, event):
        self.index = (self.index - 1) % len(self.files)
        self.update_display()
                
    def pointing1(self, event):
        if event.inaxes == self.ax0 and event.xdata is not None:
            xmin, xmax = self.ax0.get_xlim()
            ymin, ymax = self.ax0.get_ylim()

            x1 = int((event.xdata - xmin) / (xmax - xmin) * self.nx)
            y1 = int((event.ydata - ymin) / (ymax - ymin) * self.ny)
        
            # Array bound safety
            if 0 <= y1 < self.cube_shape[1] and 0 <= x1 < self.cube_shape[2]:
                if self.cube_shape[0] == 4:
                    # Overwrites line data instantly without touching axes formatting or cursors
                    self.line_obs1.set_data(self.wl, self.cube_obs[0, y1, x1, :])
                    self.line_obs2.set_data(self.wl, self.cube_obs[1, y1, x1, :])
                    self.line_obs3.set_data(self.wl, self.cube_obs[2, y1, x1, :])
                    self.line_obs4.set_data(self.wl, self.cube_obs[3, y1, x1, :])
                elif self.cube_shape[0] == 1:
                    self.line_obs1.set_data(self.wl, self.cube_obs[0, y1, x1, :])

        self.fig.canvas.draw_idle()
    
    def pointing2(self, event):
        if self.wavelength_locked:
            return
        
        if event.inaxes == self.ax1 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[0, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

            self.update_wavelength_indicator(self.wl[wl_ind])

        self.fig.canvas.draw_idle()
    
    def pointing3(self, event):
        if self.wavelength_locked:
            return
    
        if event.inaxes == self.ax2 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[1, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)
            self.update_wavelength_indicator(self.wl[wl_ind])

        self.fig.canvas.draw_idle()
    
    def pointing4(self, event):
        if self.wavelength_locked:
            return

        if event.inaxes == self.ax3 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[2, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)
            self.update_wavelength_indicator(self.wl[wl_ind])

        self.fig.canvas.draw_idle()
    
    def pointing5(self, event):
        if self.wavelength_locked:
            return

        if event.inaxes == self.ax4 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[3, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)
            self.update_wavelength_indicator(self.wl[wl_ind])

        self.fig.canvas.draw_idle()

class spect_inv_check_files():

    """Tool for spectral inspection including the pyMilne inversion results
        Parameters:
        1. cube_obs: Spectropolarimetric observations (Stokes vector, H, W, Wavelenght)
        2. cube_inv: Profile fits from inversion results (Stokes vector, H, W, Wavelenght)
    """

    def __init__(self, files_obs, files_inv, contour_image=None, levels=None):
        self.files_obs = files_obs
        self.files_obs = files_inv
        self.index = 0
        self.contour_image = contour_image
        self.levels = levels

    def load_current_cube(self):
        with fits.open(self.files_obs[self.index]) as hdul:
            self.cube_obs = np.array(hdul[0].data)
            self.scan_pos = hdul[1].data
            self.header_obs = hdul[0].header
        self.stokes_fov_avg = np.nanmean(self.cube_obs, axis=(1,2))
        self.cube_shape = self.cube_obs.shape
        self.bg_map = self.cube_obs[0,:,:,0]

        if isinstance(self.files_obs[self.index], bool) == False:
            with fits.open(self.files_obs[self.index]) as hdul:
                self.cube_inv = np.transpose(np.array(hdul[1].data)[0], (2, 0, 1, 3))
                self.inv_models = hdul[0].data
                self.scan_pos_inv = hdul[2].data
        else:
            self.cube_inv = False
            self.inv_models = False
            self.scan_pos_inv = False

        self.slit_scale=self.header_obs["CDELT2"]
        self.scan_scale=self.header_obs["STEP_X"]     
        
    def set_parameters(self, lam=None, cont_value=1):
        self.load_current_cube()
        self.lam = lam
        self.cont = cont_value

        scale_x = self.scan_scale  
        scale_y = self.slit_scale
        xmin, ymin = 0.0, 0.0  # Starting coordinates

        self.ny, self.nx = self.bg_map.shape
        self.extent_plot = [xmin, xmin + self.nx * scale_x, ymin, ymin + self.ny * scale_y]
        self.wl=np.array(self.scan_pos)
        self.wl_inv=np.array(self.scan_pos_inv)
        
    def inspect(self, chi=False, cmap_context='gray'):

        self.cmap_bg = cmap_context
        self.fig = plt.figure(figsize=(15,10))
        plt.subplots_adjust(bottom=0.15)
        spec = gridspec.GridSpec(ncols=2, nrows=4, figure=self.fig)
        self.ax0 = self.fig.add_subplot(spec[0:4, 0:1])
        self.ax1 = self.fig.add_subplot(spec[0, 1])
        self.ax2 = self.fig.add_subplot(spec[1, 1])
        self.ax3 = self.fig.add_subplot(spec[2, 1])
        self.ax4 = self.fig.add_subplot(spec[3, 1])

        if chi != True: 
            self.p1 = self.ax0.imshow(self.bg_map, origin='lower', cmap=self.cmap_bg, aspect='equal', extent=self.extent_plot)
            divider = make_axes_locatable(self.ax0)
            cax1 = divider.append_axes('right', size='5%', pad="1%")
            self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
            self.ax0.set_xlabel("Scan (arcsec)")
            self.ax0.set_ylabel("Slit (arcsec)")
        else:
            self.chi_calculation_full()
            self.p1 = self.ax0.imshow(self.chi_cube_full, origin='lower', aspect='equal', extent=self.extent_plot)
            divider = make_axes_locatable(self.ax0)
            cax1 = divider.append_axes('right', size='5%', pad="1%")
            self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
            self.ax0.set_xlabel("Scan (arcsec)")
            self.ax0.set_ylabel("Slit (arcsec)")

        self.p1 = self.ax0.imshow(self.bg_map, origin='lower', cmap=self.cmap_bg, aspect='equal', extent=self.extent_plot)
        divider = make_axes_locatable(self.ax0)
        cax1 = divider.append_axes('right', size='5%', pad="1%")
        self.cb1=self.fig.colorbar(self.p1, cax=cax1, orientation='vertical')
        self.ax0.set_xlabel("Scan (arcsec)")
        self.ax0.set_ylabel("Slit (arcsec)")

        self.ax1.plot(self.wl, self.stokes_fov_avg[0]/self.cont, color='orange', label='Mean')
        self.ax2.plot(self.wl, self.stokes_fov_avg[1]/self.cont, color='orange', label='Mean')
        self.ax3.plot(self.wl, self.stokes_fov_avg[2]/self.cont, color='orange', label='Mean')
        self.ax4.plot(self.wl, self.stokes_fov_avg[3]/self.cont, color='orange', label='Mean')

        self.line_obs1, = self.ax1.plot([], [], color='black', label='Observed')
        self.line_obs2, = self.ax2.plot([], [], color='black', label='Observed')
        self.line_obs3, = self.ax3.plot([], [], color='black', label='Observed')
        self.line_obs4, = self.ax4.plot([], [], color='black', label='Observed')
        self.line_syn1, = self.ax1.plot([], [], color='blue', label='Syntetic - Inv')
        self.line_syn2, = self.ax2.plot([], [], color='blue', label='Syntetic - Inv')
        self.line_syn3, = self.ax3.plot([], [], color='blue', label='Syntetic - Inv')
        self.line_syn4, = self.ax4.plot([], [], color='blue', label='Syntetic - Inv')

        self.ax2.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax3.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax4.hlines(3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax2.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax3.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax4.hlines(-3e-3, self.wl[0], self.wl[-1], colors='red', linestyles='dashed')
        self.ax1.set_ylabel(r'$I/I_c$')
        self.ax2.set_ylabel(r'$U/I_c$')
        self.ax3.set_ylabel(r'$Q/I_c$')
        self.ax4.set_ylabel(r'$V/I_c$')
        self.ax4.set_xlabel('Wavelength [Å]')
        self.ax1.legend()
        self.ax2.legend()
        self.ax3.legend()
        self.ax4.legend()
        self.ax1.grid()
        self.ax2.grid()
        self.ax3.grid()
        self.ax4.grid()
        self.ax1.set_ylim([0.0,1.1])
        self.ax2.set_ylim([-0.05,0.05])
        self.ax3.set_ylim([-0.05,0.05])
        self.ax4.set_ylim([-0.1,0.1])
        self.ax1.set_xlim([self.wl[0],self.wl[-1]])
        self.ax2.set_xlim([self.wl[0],self.wl[-1]])
        self.ax3.set_xlim([self.wl[0],self.wl[-1]])
        self.ax4.set_xlim([self.wl[0],self.wl[-1]])
        self.cursor1 = Cursor(self.ax0, horizOn = True, vertOn = True, color = 'red',linewidth = '0.5')
        self.cid1= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing1)
        self.cursor2 = Cursor(self.ax1, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
        self.cid2= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing2)
        self.cursor3 = Cursor(self.ax2, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
        self.cid3= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing3)
        self.cursor4 = Cursor(self.ax3, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
        self.cid4= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing4)
        self.cursor5 = Cursor(self.ax4, horizOn = False, vertOn = True, color = 'blue',linewidth = '0.5')
        self.cid5= self.fig.canvas.mpl_connect("motion_notify_event", self.pointing5)

        # Add Previous and Next buttons
        ax_prev = plt.axes([0.35, 0.03, 0.12, 0.05])
        ax_next = plt.axes([0.53, 0.03, 0.12, 0.05])
        self.btn_prev = Button(ax_prev, "Previous")
        self.btn_prev.on_clicked(self.prev_file)
        self.btn_next = Button(ax_next, "Next")
        self.btn_next.on_clicked(self.next_file)

        self.update_title()
        plt.show()

    def update_title(self):
        filename = self.files_obs[self.index].split("/")[-1]
        self.fig.suptitle(f"File [{self.index+1}/{len(self.files_obs)}]: {filename}")
    
    def update_display(self):
        self.load_current_cube()
        self.ny, self.nx = self.bg_map.shape

        self.p1.set_data(self.bg_map)
        vmin, vmax = np.nanmin(self.bg_map), np.nanmax(self.bg_map)
        self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.ax1.set_data(self.wl, self.stokes_fov_avg[0] / self.cont)
        self.ax2.set_data(self.wl, self.stokes_fov_avg[1] / self.cont)
        self.ax3.set_data(self.wl, self.stokes_fov_avg[2] / self.cont)
        self.ax4.set_data(self.wl, self.stokes_fov_avg[3] / self.cont)

        for line in [self.line_obs1,self.line_obs2,self.line_obs3,self.line_obs4]:
            line.set_data([], [])
        for syn_line in [self.line_syn1, self.line_syn2, self.line_syn3, self.line_syn4]:
            syn_line.set_data([],[])

        self.update_title()
        self.fig.canvas.draw_idle()
    
    def next_file(self, event):
        self.index = (self.index + 1) % len(self.files_obs)
        self.update_display()
    
    def prev_file(self, event):
        self.index = (self.index - 1) % len(self.files_obs)
        self.update_display()
                    
       
    def pointing1(self, event):
        if event.inaxes == self.ax0 and event.xdata is not None:
            xmin, xmax = self.ax0.get_xlim()
            ymin, ymax = self.ax0.get_ylim()

            x1 = int((event.xdata - xmin) / (xmax - xmin) * self.nx)
            y1 = int((event.ydata - ymin) / (ymax - ymin) * self.ny)
        
            # Array bound safety
            if 0 <= y1 < self.cube_shape[1] and 0 <= x1 < self.cube_shape[2]:
                self.line_obs1.set_data(self.wl, self.cube_obs[0, y1, x1, :])
                self.line_obs2.set_data(self.wl, self.cube_obs[1, y1, x1, :])
                self.line_obs3.set_data(self.wl, self.cube_obs[2, y1, x1, :])
                self.line_obs4.set_data(self.wl, self.cube_obs[3, y1, x1, :])
                self.line_syn1.set_data(self.wl_inv, self.cube_inv[0, y1, x1, :])
                self.line_syn2.set_data(self.wl_inv, self.cube_inv[1, y1, x1, :])
                self.line_syn3.set_data(self.wl_inv, self.cube_inv[2, y1, x1, :])
                self.line_syn4.set_data(self.wl_inv, self.cube_inv[3, y1, x1, :])

        self.fig.canvas.draw_idle()
    
    def pointing2(self, event):
        if event.inaxes == self.ax1 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[0, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()
    
    def pointing3(self, event):
        if event.inaxes == self.ax2 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[1, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()
    
    def pointing4(self, event):
        if event.inaxes == self.ax3 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[2, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()
    
    def pointing5(self, event):
        if event.inaxes == self.ax4 and event.xdata is not None:
            wl = event.xdata
            wl_ind = np.argmin(np.abs(self.wl - wl))
            img_data = self.cube_obs[3, :, :, wl_ind]    
            self.p1.set_data(img_data)
            vmin, vmax = np.nanmin(img_data), np.nanmax(img_data)
            self.p1.set_clim(vmin=vmin, vmax=vmax)

        self.fig.canvas.draw_idle()

    def chi_calculation_full(self, weights=[1, 1, 1, 1], error=[3e-3, 3e-3, 3e-3, 3e-3]):
        self.weights = weights
        self.error = error
        #calculate chi-square cube considering the weights and errors per stokes parameter
        self.chi_cube_full = np.zeros((self.cube_obs.shape[1], self.cube_obs.shape[2]))
        lm = 4*self.wl.shape[0] - 9 # Constant - degree freedom VFISV case
        for stk in range(4):
            for i in range(self.cube_obs.shape[1]):
                for j in range(self.cube_obs.shape[2]):
                    if np.isnan(self.cube_obs[stk, i, j, :]).all() or np.isnan(self.cube_inv[stk, i, j, :]).all():
                        self.chi_cube_full[i, j] = np.nan
                    else:
                        self.chi_cube_full[i, j] += np.nansum(((self.cube_obs[stk, i, j, :] - self.cube_inv[stk, i, j, :])**2) * (self.weights[stk] / self.error[stk])**2)
        self.chi_cube_full /= lm    

    def chi_calculation_specific(self, line, width=1, weights=[1, 1, 1, 1], error=[3e-3, 3e-3, 3e-3, 3e-3]):
        self.line = line
        self.width = width
        self.line_0 = line - width / 2
        self.line_1 = line + width / 2
        self.wvl_range = np.where((self.wl >= self.line_0) & (self.wl <= self.line_1))[0]
        lm = 4*self.wvl_range.shape[0] - 9 # Constant - degree freedom VFISV case
        self.cube_obs_partial = self.cube_obs[:, :, :, self.wvl_range]
        self.cube_inv_partial = self.cube_inv[:, :, :, self.wvl_range]
        #Ask the user if they want to plot the observed and syntetic profiles for a specific pixel
        plot_profiles = input("Do you want to plot the observed and syntetic profiles for a specific pixel? (y/n): ")
        if plot_profiles.lower() == 'y':    
            plt.figure(figsize=(10, 8))
            plt.subplot(2, 2, 1)
            plt.plot(self.wl[self.wvl_range], self.cube_obs_partial[0, 50, 50, :], color='black', label='Observed')
            plt.plot(self.wl[self.wvl_range], self.cube_inv_partial[0, 50, 50, :], color='blue', label='Syntetic - Inv')
            plt.title('Stokes I')
            plt.xlabel('Wavelength [Å]')
            plt.ylabel('Intensity')
            plt.legend()
            plt.subplot(2, 2, 2)
            plt.plot(self.wl[self.wvl_range], self.cube_obs_partial[1, 50, 50, :], color='black', label='Observed')
            plt.plot(self.wl[self.wvl_range], self.cube_inv_partial[1, 50, 50, :], color='blue', label='Syntetic - Inv')
            plt.title('Stokes Q')
            plt.xlabel('Wavelength [Å]')
            plt.ylabel('Intensity')
            plt.legend()
            plt.subplot(2, 2, 3)
            plt.plot(self.wl[self.wvl_range], self.cube_obs_partial[2, 50, 50, :], color='black', label='Observed')
            plt.plot(self.wl[self.wvl_range], self.cube_inv_partial[2, 50, 50, :], color='blue', label='Syntetic - Inv')
            plt.title('Stokes U')
            plt.xlabel('Wavelength [Å]')
            plt.ylabel('Intensity')
            plt.legend()
            plt.subplot(2, 2, 4)
            plt.plot(self.wl[self.wvl_range], self.cube_obs_partial[3, 50, 50, :], color='black', label='Observed')
            plt.plot(self.wl[self.wvl_range], self.cube_inv_partial[3, 50, 50, :], color='blue', label='Syntetic - Inv')
            plt.title('Stokes V')
            plt.xlabel('Wavelength [Å]')
            plt.ylabel('Intensity')
            plt.legend()
            plt.tight_layout()
            plt.show()          
        #calculate chi-square cube considering the weights and errors per stokes parameter
        self.chi_cube = np.zeros((self.cube_obs_partial.shape[1], self.cube_obs_partial.shape[2]))
        for stk in range(4):
            for i in range(self.cube_obs_partial.shape[1]):
                for j in range(self.cube_obs_partial.shape[2]):
                    if np.isnan(self.cube_obs_partial[stk, i, j, :]).all() or np.isnan(self.cube_inv_partial[stk, i, j, :]).all():
                        self.chi_cube[i, j] = np.nan
                    else:
                        self.chi_cube[i, j] += np.nansum(((self.cube_obs_partial[stk, i, j, :] - self.cube_inv_partial[stk, i, j, :])**2) * (weights[stk] / error[stk])**2)
        self.chi_cube = self.chi_cube/lm
        #plot the chi-square cube
        plt.figure(figsize=(10, 8))
        plt.imshow(self.chi_cube.T, origin='lower', cmap='viridis', aspect='auto', vmin=0, vmax=50)
        plt.colorbar(label='Chi-square')
        plt.title(f'Chi-square map for line {self.line} Å')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.show()

    def check_infered_model(self):
        #Plot Longitudinal Magnetic Field, Transversal Magnetic Field and LOS Velocity from the inversion results
        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        B_long = self.inv_models[0, :, :, 0]*np.cos(self.inv_models[0, :, :, 1])
        B_tran = self.inv_models[0, :, :, 0]*np.sin(self.inv_models[0, :, :, 1])
        plt.imshow(-B_long, origin='lower', cmap='RdBu_r', vmin=-800, vmax=800, aspect='equal', extent=self.extent_plot)
        plt.colorbar(label='B_long [G]')
        plt.title('Longitudinal Magnetic Field')
        plt.subplot(1, 3, 2)
        plt.imshow(B_tran, origin='lower', cmap='gray', aspect='equal', extent=self.extent_plot)
        plt.colorbar(label='B_trans [G]')
        plt.title('Transversal Magnetic Field')
        plt.subplot(1, 3, 3)
        plt.imshow(self.inv_models[0, :, :, 3], origin='lower', cmap='seismic', vmin=-6, vmax=6, aspect='equal', extent=self.extent_plot)
        plt.colorbar(label='LOS Velocity [km/s]')
        plt.title('LOS Velocity')
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    file_name_obs = input("Enter the name of the calibrated observed Stokes data file (For several use '*' as a regular expression):")
    file_name_inv = input("Enter the name of the syntetic Stokes data file, enter None if not want to include it (For several use '*' as a regular expression.):") 

    list_obs_files = glob.glob(file_name_obs)
    list_inv_files = glob.glob(file_name_inv)
    list_obs_files.sort()
    list_inv_files.sort()

    if file_name_inv != 'None':
        if len(list_obs_files) == 1:
            hdul_obs = fits.open(list_obs_files[0]) 
            stk_data_obs = hdul_obs[0].data
            stk_data_wl_obs = hdul_obs[1].data
            stk_header = hdul_obs[0].header
            hdul_inv = fits.open(list_inv_files[0])
            stk_data_inv = hdul_inv[1].data
            stk_data_wl_inv = hdul_inv[2].data
            checking_obs_inv=spect_inv_check(stk_data_obs, stk_header, file_name_obs, stk_data_inv, inv_models=hdul_inv[0].data)
            checking_obs_inv.set_parameters(stk_data_wl_obs*10, stk_data_wl_inv)
            checking_obs_inv.inspect(chi=False)
            #checking_obs_inv.chi_calculation_specific(line=6302.5, width=0.4)
            checking_obs_inv.check_infered_model(Bl_lims=[-200,200], Bt_lims=[200,0], vlos_lims=[-4,4])
        else:
            checking_obs_inv=spect_inv_check_files(list_obs_files, list_inv_files, list_obs_files[0])
            checking_obs_inv.set_parameters()
            checking_obs_inv.inspect(chi=False)
            #checking_obs_inv.chi_calculation_specific(line=6302.5, width=0.4)
            checking_obs_inv.check_infered_model()

    else:
        if len(list_obs_files) == 1:
            hdul_obs = fits.open(list_obs_files[0]) 
            stk_data_obs = hdul_obs[0].data
            stk_data_wl_obs = hdul_obs[1].data
            stk_header = hdul_obs[0].header
            checking_obs=spect_check(stk_data_obs, stk_header, list_obs_files[0])
            checking_obs.set_parameters(stk_data_wl_obs*10)
            checking_obs.inspect()
        else:
            checking_obs=spect_check_files(list_obs_files)
            checking_obs.set_parameters()
            checking_obs.inspect()