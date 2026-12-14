'''
experiment_methods.py

    Methods for processing data. Methods in this module should take a measurement as their first argumenet and return data_var and coord_var dictionaries with key:value pairs corresponding to variable names and data respectively, which are then eventually added to a measurement.

'''
import numpy as np
import pandas as pd
import xarray as xr
import scipy.optimize as opt
import scipy.fft as fft
import scipy.signal as sig
import scipy as sp
import matplotlib.pyplot as plt
import orenstein_analysis.experiment.fit_functions as ff
from itertools import product
import warnings

def fit_birefringence(measurement, x_var, y_var, p0=None, FourTheta=True, fit_type='sin'):
    '''
    fits a corotation scan to 2theta and 4theta components.

    y(x) = a1*sin(2*(x + phi1)) + a2*sin(4*(x + phi2)) + b

    args:
        - measurement(Dataset):
        - x(string):
        - y(string):
        - p0:           guess
        - FourTheta:    whether to use 4theta term or not
        - fit_type:     whether to fit 'sin' or 'cos'

    returns:
        - data_vars:                dict of tuples (None, val) where the name is a fit parameter and val the corresponding value.
        - coord_vars:               set to None.

    *kwargs:
        - p0:                       list of arguments
    '''
    x = measurement[x_var].data.flatten()
    y = measurement[y_var].data.flatten()

    # setup fit function and guess
    if fit_type=='sin':
        if FourTheta==True:
            redef_angles = redefine_fit_angles
            f = lambda var, a2, phi2, a1, phi1, b: a1*np.sin(2*(var+phi1)/180*np.pi) + a2*np.sin(4*(var+phi2)/180*np.pi) + b
            if p0==None:
                a10 = (1/2)*np.max(y)
                a20 = (1/2)*np.max(y)
                phi10 = 0
                phi20 = 0
                b = (1/2)*np.max(y)
                p0 = [a20, phi20, a10, phi10, b]
            names = [f'4Theta Amplitude ({y_var})', f'4Theta Angle ({y_var})', f'Birefringence Amplitude ({y_var})', f'Birefringence Angle ({y_var})', f'Birefringence Offset ({y_var})']
    if fit_type=='cos':
        if FourTheta==True:
            redef_angles = redefine_fit_angles
            f = lambda var, a2, phi2, a1, phi1, b: a1*np.cos(2*(var+phi1)/180*np.pi) + a2*np.cos(4*(var+phi2)/180*np.pi) + b
            if p0==None:
                a10 = (1/2)*np.max(y)
                a20 = (1/2)*np.max(y)
                phi10 = 0
                phi20 = 0
                b = (1/2)*np.max(y)
                p0 = [a20, phi20, a10, phi10, b]
            names = [f'4Theta Amplitude ({y_var})', f'4Theta Angle ({y_var})', f'Birefringence Amplitude ({y_var})', f'Birefringence Angle ({y_var})', f'Birefringence Offset ({y_var})']
    if fit_type=='sin':
        if FourTheta==False:
            redef_angles = redefine_fit_angles_2
            f = lambda var, a1, phi1, b: a1*np.sin(2*(var+phi1)/180*np.pi) + b
            if p0==None:
                a10 = (1/2)*np.max(y)
                phi10 = 0
                b = (1/2)*np.max(y)
                p0 = [a10, phi10, b]
            names = [f'Birefringence Amplitude ({y_var})', f'Birefringence Angle ({y_var})', f'Birefringence Offset ({y_var})']
    if fit_type=='cos':
        if FourTheta==False:
            redef_angles = redefine_fit_angles_2
            f = lambda var, a1, phi1, b: a1*np.cos(2*(var+phi1)/180*np.pi) + b
            if p0==None:
                a10 = (1/2)*np.max(y)
                phi10 = 0
                b = (1/2)*np.max(y)
                p0 = [a10, phi10, b]
            names = [f'Birefringence Amplitude ({y_var})', f'Birefringence Angle ({y_var})', f'Birefringence Offset ({y_var})']
    popt, pcov = opt.curve_fit(f, x, y, p0=p0)
    perr = np.sqrt(np.diag(pcov))
    xfit = np.linspace(x[0], x[-1],1000)
    yfit = np.asarray([f(i, *popt) for i in xfit])
    popt = redef_angles(popt)
    data_vars = {}
    coord_vars= {}
    attrs = {'fit_type':fit_type}
    for ii, name in enumerate(names):
        data_vars[name] = ((), popt[ii])
        data_vars[f'{name} Variance'] = ((), perr[ii])

    # decompose into diagonal and off-diagonal tensor elements, which can be useful
    if FourTheta==True:
        idx1 = 2
        idx2 = 3
    elif FourTheta==False:
        idx1 = 0
        idx2 = 1
    diagonal = popt[idx1]*np.cos(2*popt[idx2]*np.pi/180)
    off_diagonal = popt[idx1]*np.sin(2*popt[idx2]*np.pi/180)
    diagonal_var = np.sqrt((np.cos(2*popt[idx2]*np.pi/180)**2)*perr[idx1]**2 + ((2*popt[idx1]*np.sin(2*popt[idx2]*np.pi/180))**2)*(perr[idx2]*np.pi/180)**2) # error propagation formula
    off_diagonal_var = np.sqrt((np.sin(2*popt[idx2]*np.pi/180)**2)*perr[idx1]**2 + ((2*popt[idx1]*np.cos(2*popt[idx2]*np.pi/180))**2)*(perr[idx2]*np.pi/180)**2) # error propagation formula
    data_vars[f'Diagonal Birefringence ({y_var})'] = ((), diagonal)
    data_vars[f'Off-diagonal Birefringence ({y_var})'] = ((), off_diagonal)
    data_vars[f'Diagonal Birefringence ({y_var}) Variance'] = ((), diagonal_var)
    data_vars[f'Off-diagonal Birefringence ({y_var}) Variance'] = ((), off_diagonal_var)

    # lastly, add in the fits as variables to be viewable later
    coord_vars[x_var+f' ({y_var} fit)'] = xfit
    data_vars[y_var+' (fit)'] = ((x_var+f' ({y_var} fit)'), yfit)
    return data_vars, coord_vars, attrs

def meas_fft(measurement, x_var, y_var, padding_fraction=1):

    xdata = measurement[x_var].data
    ydata = measurement[y_var].data
    dx = xdata[1]-xdata[0]
    if padding_fraction!=0:
        #dx = xdata[1]-xdata[1] # is this a bug?
        l = len(xdata)
        xdata = np.concatenate([xdata,xdata[-1]+dx*(1+np.arange(int(padding_fraction*l)))])
        ydata = np.concatenate([ydata,np.zeros(int(padding_fraction*l))])
    yfft = fft.fft(ydata)*dx
    freqs = fft.fftfreq(len(xdata), dx)
    sortindices = np.argsort(freqs)
    freqs = freqs[sortindices]
    yfft = yfft[sortindices]
    data_vars = {}
    coord_vars= {}
    attrs = {}
    freqname = f'{x_var} freqs'
    if x_var == 'Time Delay (ps)':
        freqname = 'Frequency (THz)'
        freqs = freqs
    coord_vars[freqname] = freqs
    data_vars[f'FFT[{y_var}]'] = ((freqname), yfft)
    data_vars[f'P[{y_var}]'] = ((freqname), np.real(yfft*np.conjugate(yfft))) # used to be np.abs(yfft)**2, which is equivalent
    data_vars[f'Re(FFT[{y_var}])'] = ((freqname), np.real(yfft))
    data_vars[f'Im(FFT[{y_var}])'] = ((freqname), np.imag(yfft))
    return data_vars, coord_vars, attrs

def savgol_smooth(measurement, x_var, y_var, window_length=None, window_frac=0.1, polyorder=4):
    if window_length is None:
        window_length=int(len(ydata)*window_frac)
    ydata = measurement[y_var].data
    ydata_smoothed = sig.savgol_filter(ydata, window_length=window_length, polyorder=polyorder)
    data_vars = {f'{y_var} smoothed':((x_var), ydata_smoothed)}
    coord_vars= {}
    attrs = {}
    return data_vars, coord_vars, attrs

def savgol_subtract(measurement, x_var, y_var, window_frac=1, polyorder=2):

    ydata = measurement[y_var].data
    background = sig.savgol_filter(ydata, window_length=int(len(ydata)*window_frac), polyorder=polyorder)
    ydata_subtract = ydata - background
    data_vars = {}
    coord_vars= {}
    data_vars[f'{y_var} background'] = ((x_var), background)
    data_vars[f'{y_var} BS'] = ((x_var), ydata_subtract)
    attrs = {}
    return data_vars, coord_vars, attrs

def fit_ndamped_meas(measurement, x_var, y_vars, n_damped, n_over_damped, p0=None, freq_bounds=None, bounds=None, normalize=False, kwargs_dict={}, method='least_squares'):

    if type(y_vars) is not list:
        y_vars = [y_vars]
    x = measurement[x_var].data.flatten()
    ys = [measurement[y_var].data.flatten() for y_var in y_vars]
    opt_params, var, x_fit, ys_fit, ys_guess = fit_ndamped(x, ys, n_damped, n_over_damped, p0, bounds=bounds, freq_bounds=freq_bounds, normalize=normalize, kwargs_dict=kwargs_dict, method=method)
    freqs, damps, cs, d_amps, d_phis, od_amps1, od_amps2 = opt_params
    var_freqs, var_damps, var_cs, var_d_amps, var_d_phis, var_od_amps1, var_od_amps2 = var
    data_vars = {}
    coord_vars= {}
    attrs = {}
    #coord_vars['Mode Params'] = ['Frequency (THz)', 'Damping (THz)', 'Amplitude', 'Phase', 'Type']
    for ii, y_var in enumerate(y_vars):
        coord_vars[x_var+f' ({y_var} fit)'] = x_fit
        data_vars[f'{y_var} (fit)'] = ((x_var+f' ({y_var} fit)'), ys_fit[ii])
        data_vars[f'{y_var} (fit guess)'] = ((x_var+f' ({y_var} fit)'), ys_guess[ii])
        for jj, f in enumerate(freqs):
            data_vars[f'Fit Offset ({y_var})'] = ((), cs[ii])
            data_vars[f'Fit Offset Variance ({y_var})'] = ((), var_cs[ii])
            if jj<n_damped:
                data_vars[f'Mode {jj+1} Amplitude ({y_var})'] = ((), d_amps[ii][jj])
                data_vars[f'Mode {jj+1} Amplitude Variance ({y_var})'] = ((), var_d_amps[ii][jj])
                data_vars[f'Mode {jj+1} Phase ({y_var})'] = ((), d_phis[ii][jj])
                data_vars[f'Mode {jj+1} Phase Variance ({y_var})'] = ((), var_d_phis[ii,jj])
                data_vars[f'Mode {jj+1} Type ({y_var})'] = ((), 'under damped')
            else:
                data_vars[f'Mode {jj+1} Amplitude 1 ({y_var})'] = ((), od_amps1[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} Amplitude Variance ({y_var})'] = ((), var_od_amps1[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} Amplitude 2 ({y_var})'] = ((), od_amps2[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} Amplitude 2 Variance ({y_var})'] = ((), var_od_amps2[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} Type ({y_var})'] = ((), 'over damped')      
    for ii, f in enumerate(freqs):
            data_vars[f'Mode {ii+1} Frequency (THz)'] = ((), f)
            data_vars[f'Mode {ii+1} Frequency Variance (THz)'] = ((), var_freqs[ii])
            data_vars[f'Mode {ii+1} Damping (THz)'] = ((), damps[ii])
            data_vars[f'Mode {ii+1} Damping Variance (THz)'] = ((), var_damps[ii])
            if ii<n_damped:
                data_vars[f'Mode {ii+1} Type'] = ((), 'under damped')
            else:
                data_vars[f'Mode {ii+1} Type'] = ((), 'over damped')
    attrs['ndamped fit params'] = opt_params

    return data_vars, coord_vars, attrs

def fit_fft_ndamped_meas(measurement, x_var, y_vars, n_damped, n_over_damped, p0=None, freq_bounds=None, bounds=None, normalize=False, kwargs_dict={}, method='least_squares'):

    if type(y_vars) is not list:
        y_vars = [y_vars]
    x = measurement[x_var].data.flatten()
    ys = [measurement[y_var].data.flatten() for y_var in y_vars]
    opt_params, var, x_fit, ys_fit, ys_guess = fit_fft_ndamped(x, ys, n_damped, n_over_damped, p0, bounds=bounds, freq_bounds=freq_bounds, normalize=normalize, kwargs_dict=kwargs_dict, method=method)
    freqs, damps, d_amps, d_phis, od_amps1, od_amps2 = opt_params
    var_freqs, var_damps, var_d_amps, var_d_phis, var_od_amps1, var_od_amps2 = var
    data_vars = {}
    coord_vars= {}
    attrs = {}
    #coord_vars['Mode Params'] = ['Frequency (THz)', 'Damping (THz)', 'Amplitude', 'Phase', 'Type']
    for ii, y_var in enumerate(y_vars):
        coord_vars[x_var+f' ({y_var} fit)'] = x_fit
        data_vars[f'{y_var} (fit)'] = ((x_var+f' ({y_var} fit)'), ys_fit[ii])
        data_vars[f'{y_var} (fit guess)'] = ((x_var+f' ({y_var} fit)'), ys_guess[ii])
        for jj, f in enumerate(freqs):
            if jj<n_damped:
                data_vars[f'Mode {jj+1} FFT Amplitude ({y_var})'] = ((), d_amps[ii][jj])
                data_vars[f'Mode {jj+1} FFT Amplitude Variance ({y_var})'] = ((), var_d_amps[ii][jj])
                data_vars[f'Mode {jj+1} FFT Phase ({y_var})'] = ((), d_phis[ii][jj])
                data_vars[f'Mode {jj+1} FFT Phase Variance ({y_var})'] = ((), var_d_phis[ii,jj])
                data_vars[f'Mode {jj+1} FFT Type ({y_var})'] = ((), 'under damped')
            else:
                data_vars[f'Mode {jj+1} FFT Amplitude 1 ({y_var})'] = ((), od_amps1[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} FFT Amplitude Variance ({y_var})'] = ((), var_od_amps1[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} FFT Amplitude 2 ({y_var})'] = ((), od_amps2[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} FFT Amplitude 2 Variance ({y_var})'] = ((), var_od_amps2[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} FFT Type ({y_var})'] = ((), 'over damped')      
    for ii, f in enumerate(freqs):
            data_vars[f'Mode {ii+1} FFT Frequency (THz)'] = ((), f)
            data_vars[f'Mode {ii+1} FFT Frequency Variance (THz)'] = ((), var_freqs[ii])
            data_vars[f'Mode {ii+1} FFT Damping (THz)'] = ((), damps[ii])
            data_vars[f'Mode {ii+1} FFT Damping Variance (THz)'] = ((), var_damps[ii])
            if ii<n_damped:
                data_vars[f'Mode {ii+1} FFT Type'] = ((), 'under damped')
            else:
                data_vars[f'Mode {ii+1} FFT Type'] = ((), 'over damped')
    attrs['FFT ndamped fit params'] = opt_params

    return data_vars, coord_vars, attrs

def fit_pow_ndamped_meas(measurement, x_var, y_vars, n_damped, n_over_damped, p0=None, freq_bounds=None, bounds=None, normalize=False, kwargs_dict={}, method='least_squares'):

    if type(y_vars) is not list:
        y_vars = [y_vars]
    x = measurement[x_var].data.flatten()
    ys = [measurement[y_var].data.flatten() for y_var in y_vars]
    opt_params, var, x_fit, ys_fit, ys_guess = fit_pow_ndamped(x, ys, n_damped, n_over_damped, p0, bounds=bounds, freq_bounds=freq_bounds, normalize=normalize, kwargs_dict=kwargs_dict, method=method)
    freqs, damps, d_amps, od_amps, od_phis = opt_params
    var_freqs, var_damps, var_d_amps, var_od_amps, var_od_phis = var
    data_vars = {}
    coord_vars= {}
    attrs = {}
    #coord_vars['Mode Params'] = ['Frequency (THz)', 'Damping (THz)', 'Amplitude', 'Phase', 'Type']
    for ii, y_var in enumerate(y_vars):
        coord_vars[x_var+f' ({y_var} fit)'] = x_fit
        data_vars[f'{y_var} (fit)'] = ((x_var+f' ({y_var} fit)'), ys_fit[ii])
        data_vars[f'{y_var} (fit guess)'] = ((x_var+f' ({y_var} fit)'), ys_guess[ii])
        for jj, f in enumerate(freqs):
            if jj<n_damped:
                data_vars[f'Mode {jj+1} Pow Amplitude ({y_var})'] = ((), d_amps[ii][jj])
                data_vars[f'Mode {jj+1} Pow Amplitude Variance ({y_var})'] = ((), var_d_amps[ii][jj])
                data_vars[f'Mode {jj+1} Pow Phase ({y_var})'] = ((), 0)
                data_vars[f'Mode {jj+1} Pow Phase Variance ({y_var})'] = ((), 0)
                data_vars[f'Mode {jj+1} Pow Type ({y_var})'] = ((), 'under damped')
            else:
                data_vars[f'Mode {jj+1} Pow Amplitude 1 ({y_var})'] = ((), od_amps[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} Pow Amplitude Variance ({y_var})'] = ((), var_od_amps[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} Pow Amplitude 2 ({y_var})'] = ((), od_phis[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} Pow Amplitude 2 Variance ({y_var})'] = ((), var_od_phis[ii][jj-n_damped])
                data_vars[f'Mode {jj+1} Pow Type ({y_var})'] = ((), 'over damped')      
    for ii, f in enumerate(freqs):
            data_vars[f'Mode {ii+1} Pow Frequency (THz)'] = ((), f)
            data_vars[f'Mode {ii+1} Pow Frequency Variance (THz)'] = ((), var_freqs[ii])
            data_vars[f'Mode {ii+1} Pow Damping (THz)'] = ((), damps[ii])
            data_vars[f'Mode {ii+1} Pow Damping Variance (THz)'] = ((), var_damps[ii])
            if ii<n_damped:
                data_vars[f'Mode {ii+1} Pow Type'] = ((), 'under damped')
            else:
                data_vars[f'Mode {ii+1} Pow Type'] = ((), 'over damped')
    attrs['Pow ndamped fit params'] = opt_params

    return data_vars, coord_vars, attrs

def fit_npoly_npk_meas(measurement, x_var, y_vars, npoly, npks, p0=None,  peak_type=0, freq_bounds=None, bounds=None):
    '''
    Under construction
    '''

    if type(y_vars) is not list:
        y_vars = [y_vars]
    x = measurement[x_var].data.flatten()
    ys = [measurement[y_var].data.flatten() for y_var in y_vars]
    opt_params, var, x_fit, ys_fit, ys_guess = fit_npoly_npks(x, ys, npoly, npks, p0, peak_type, bounds=bounds, freq_bounds=freq_bounds)
    polyamps, freqs, widths, amps = opt_params
    var_polyamps, var_freqs, var_widths, var_amps = var
    data_vars = {}
    coord_vars= {}
    attrs = {}
    coord_vars['Peak Fit Params'] = ['Frequency (THz)', 'Width (THz)', 'Amplitude']
    for ii, y_var in enumerate(y_vars):
        coord_vars[x_var+f' ({y_var} fit)'] = x_fit
        data_vars[y_var+' (fit)'] = ((x_var+f' ({y_var} fit)'), ys_fit[ii])
        data_vars[y_var+' (fit guess)'] = ((x_var+f' ({y_var} fit)'), ys_guess[ii])
        for jj, f in enumerate(freqs):
            peak_params = [f, widths[jj], amps[ii][[jj]]]
            peak_var_params = [var_freqs[jj], var_widths[jj], var_amps[ii][[jj]]]
            #data_vars[f'Peak {jj+1} Params ({y_var} fit)'] = (('Peak Fit Params'), peak_params)
            #data_vars[f'Peak {jj+1} Params Variance ({y_var} fit)'] = (('Peak Fit Params'), peak_var_params)
    for ii, f in enumerate(freqs):
            data_vars[f'Peak {ii+1} Frequency (THz)'] = ((), f)
            data_vars[f'Peak {ii+1} Frequency (THz) Variance'] = ((), var_freqs[ii])
            data_vars[f'Peak {ii+1} Width (THz)'] = ((), widths[ii])
            data_vars[f'Peak {ii+1} Widths (THz) Variance'] = ((), var_widths[ii])
    attrs['peak fit params'] = opt_params

    return data_vars, coord_vars, attrs

def force_angles_continuous(measurement, x_var, angles_var='Birefringence Angle (Demod x)'):

    angles = measurement[angles_var].data
    new_angles = make_angles_continuous(angles)
    data_vars = {f'{angles_var} (continuous)':((x_var), new_angles)}
    coord_vars = {}
    attrs = {}
    return data_vars, coord_vars, attrs

def fit_ndecays_meas(measurement, x_var, y_var, n, p0=None, bounds=None, kwargs_dict={}, method='least_squares'):
    
    x = measurement[x_var].data.flatten()
    y = measurement[y_var].data.flatten()
    opt_params, var, x_fit, y_fit, y_guess = fit_ndecays(x, y, n, p0, bounds=bounds, kwargs_dict=kwargs_dict, method=method)
    A, tau, c = opt_params
    var_A, var_tau, var_c = var
    data_vars = {}
    coord_vars= {}
    attrs = {}
    coord_vars[x_var+f' ({y_var} fit)'] = x_fit
    data_vars[f'{y_var} (fit)'] = ((x_var+f' ({y_var} fit)'), y_fit)
    data_vars[f'{y_var} (fit guess)'] = ((x_var+f' ({y_var} fit)'), y_guess)
    for jj in range(n):
        data_vars[f'Channel {jj} Amplitude ({y_var} fit)'] = ((), A[jj])
        data_vars[f'Channel {jj} Amplitude Variance ({y_var} fit)'] = ((), var_A[jj])
        data_vars[f'Channel {jj} Tau ({y_var} fit)'] = ((), tau[jj])
        data_vars[f'Channel {jj} Tau Variance ({y_var} fit)'] = ((), var_tau[jj]) 
    data_vars[f'Offset ({y_var} fit)'] = ((), var_c)
    data_vars[f'Offset Variance ({y_var} fit)'] = ((), var_c)  
    #attrs['ndecay fit params'] = opt_params

    return data_vars, coord_vars, attrs

###################################
### Pump-probe polarizaton grid ###
###################################

AMPS = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']
ANGLES = ['phi_A1', 'phi_B1', 'phi_A2', 'phi_B2', 'phi_C2']
PARAMS = AMPS + ANGLES

# harmonic of each angle (2 = 2theta, 4 = 4theta) and the amplitudes it multiplies
ANGLE_TERMS = {
    'phi_A1': (2, ['A1', 'A2']),
    'phi_B1': (4, ['B1', 'B2']),
    'phi_A2': (2, ['A2']),
    'phi_B2': (2, ['B2']),
    'phi_C2': (2, ['C2']),
}
SIGN_PRIORITY = ['A1', 'B1', 'A2', 'B2', 'C2']

def _model(x1, x2, p, trig):
    deg = np.pi / 180
    s = lambda n, x, phi: trig(n*(x - phi)*deg)
    tA1 = s(2, x1, p['phi_A1'])
    tB1 = s(4, x1, p['phi_B1'])
    return (p['A1']*tA1 + p['B1']*tB1
            + p['A2']*tA1*s(2, x2, p['phi_A2'])
            + p['B2']*tB1*s(2, x2, p['phi_B2'])
            + p['C1'] + p['C2']*s(2, x2, p['phi_C2']))

def _resolve(name, tie):
    '''follow a chain of ties to the parameter that is actually fitted'''
    seen = set()
    while name in tie:
        if name in seen:
            raise ValueError(f'circular tie involving {name}')
        seen.add(name)
        name = tie[name]
    return name

def _canonicalize(p, groups, fix):
    '''
    Use the exact symmetries of the model (phase shifts that flip amplitude signs)
    to make amplitudes positive in the order SIGN_PRIORITY, respecting ties and fixes.
    The fitted curve is unchanged.
    '''
    knobs = []
    for root, members in groups.items():
        if root in fix:
            continue                                   # fixed angles can't be shifted
        harmonics = {ANGLE_TERMS[a][0] for a in members}
        if harmonics == {4}:
            shift, active = 45, members                # 45 deg flips 4theta terms
        else:
            shift = 90                                 # 90 deg flips 2theta terms, leaves 4theta alone
            active = [a for a in members if ANGLE_TERMS[a][0] == 2]
        flips = set()
        for a in active:
            for amp in ANGLE_TERMS[a][1]:
                flips ^= {amp}                         # an amplitude flipped twice is unchanged
        if any(fix.get(amp, 0) != 0 for amp in flips):
            continue                                   # can't flip a fixed nonzero amplitude
        knobs.append((members, shift, flips))

    best, best_score = None, None
    for combo in product([0, 1], repeat=len(knobs)):
        q = dict(p)
        for use, (members, shift, flips) in zip(combo, knobs):
            if use:
                for a in members:
                    q[a] += shift
                for amp in flips:
                    q[amp] = -q[amp]
        score = tuple(q[a] >= 0 for a in SIGN_PRIORITY)
        if best_score is None or score > best_score:
            best, best_score = q, score

    # wrap free angles into their natural period
    for root, members in groups.items():
        if root in fix:
            continue
        period = 90 if {ANGLE_TERMS[a][0] for a in members} == {4} else 180
        for a in members:
            best[a] = np.mod(best[a], period)
    return best

def _grid(x, n):
    '''evenly spaced points spanning the finite values of x, or all NaN if there are none'''
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.full(n, np.nan)
    return np.linspace(x.min(), x.max(), n)

def fit_pumpprobe_grid(measurement, x1_var, x2_var, y_var, p0=None, fit_type='sin',
                       n_fit=181, tie=None, fix=None, maxfev=10000):
    '''
    fits a pump-probe polarization grid scan to
    y(x1, x2) = A1*f(2*(x1-phi_A1)) + B1*f(4*(x1-phi_B1))
              + A2*f(2*(x1-phi_A1))*f(2*(x2-phi_A2))
              + B2*f(4*(x1-phi_B1))*f(2*(x2-phi_B2))
              + C1 + C2*f(2*(x2-phi_C2))
    where f is sin or cos depending on fit_type, and angles are in degrees.
    x1 is the probe angle and x2 the pump angle.

    Canonical output: amplitudes made positive in the order A1, B1, A2, B2, C2 as far as
    the constraints allow (all of them if unconstrained). C1 keeps its sign.
    phi_B1 in [0, 90); other free angles in [0, 180).

    If the fit fails, all parameters, errors, and the fitted surface are NaN, and
    'Fit Success' is False. Invalid tie/fix arguments still raise an error.

    args:
        - measurement(Dataset):
        - x1_var(string):  name of probe angle variable
        - x2_var(string):  name of pump angle variable
        - y_var(string):   name of signal variable
        - p0(dict):        initial guesses by name, e.g. {'A1': 1e-4, 'phi_A1': 30}
        - fit_type:        whether to fit 'sin' or 'cos'
        - n_fit:           number of points along each axis of the fitted surface
        - tie(dict):       angle constraints, e.g. {'phi_A2': 'phi_C2'} sets phi_A2 = phi_C2
        - fix(dict):       fixed parameter values, e.g. {'B1': 0, 'B2': 0}
        - maxfev:          maximum number of function evaluations for curve_fit

    returns:
        - data_vars:   fit parameters, their errors, fit success flag, and the fitted surface
        - coord_vars:  fine-grid coordinates for the fitted surface
        - attrs:       dict with fit_type, constraints, and fit message
    '''
    # --- validate constraints (user errors should still raise) ---
    tie = dict(tie or {})
    fix = dict(fix or {})
    for k, v in tie.items():
        if k not in ANGLES or v not in ANGLES:
            raise ValueError(f'tie only supports angles {ANGLES}, got {k}: {v}')
    for k in fix:
        if k not in PARAMS:
            raise ValueError(f'unknown parameter {k}')
        if k in tie:
            raise ValueError(f'{k} is both tied and fixed')

    groups = {}
    for a in ANGLES:
        groups.setdefault(_resolve(a, tie), []).append(a)

    for root, members in groups.items():
        if root in fix:
            continue
        amps = {amp for a in members for amp in ANGLE_TERMS[a][1]}
        if all(fix.get(amp) == 0 for amp in amps):
            fix[root] = 0

    free = [k for k in PARAMS if k not in fix and k not in tie]

    def expand(vals):
        d = dict(zip(free, vals))
        d.update(fix)
        for name in tie:
            d[name] = d[_resolve(name, tie)]
        return d

    trig = np.sin if fit_type == 'sin' else np.cos

    # --- data ---
    x1, x2, y = xr.broadcast(measurement[x1_var], measurement[x2_var], measurement[y_var])
    x1, x2, y = x1.data.flatten(), x2.data.flatten(), y.data.flatten()

    # fit grid comes from the coordinates, so its shape doesn't depend on whether the fit works
    x1fit = _grid(x1, n_fit)
    x2fit = _grid(x2, n_fit)

    mask = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(y)
    x1, x2, y = x1[mask], x2[mask], y[mask]

    # --- fit, falling back to NaN on failure ---
    p = {k: np.nan for k in PARAMS}
    err = {k: np.nan for k in PARAMS}
    success = False
    try:
        if y.size < len(free):
            raise ValueError(f'only {y.size} finite data points for {len(free)} free parameters')

        f = lambda X, *vals: _model(X[0], X[1], expand(vals), trig)

        amp = (1/2)*(np.max(y) - np.min(y))
        guess = {k: amp for k in AMPS}
        guess['C1'] = np.mean(y)
        guess.update({k: 0 for k in ANGLES})
        guess.update(p0 or {})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', opt.OptimizeWarning)
            popt, pcov = opt.curve_fit(f, (x1, x2), y, p0=[guess[k] for k in free],
                                       maxfev=maxfev)

        if not np.all(np.isfinite(popt)):
            raise RuntimeError('fit returned non-finite parameters')

        # if the covariance couldn't be estimated, keep the parameters but set errors to NaN
        with np.errstate(invalid='ignore'):
            perr = np.sqrt(np.diag(pcov))
        perr = np.where(np.isfinite(perr), perr, np.nan)

        err = dict(zip(free, perr))
        err.update({k: 0.0 for k in fix})
        for name in tie:
            err[name] = err[_resolve(name, tie)]

        p = _canonicalize(expand(popt), groups, fix)
        success = True
        message = '; '.join(str(w.message) for w in caught) or 'ok'

    except (RuntimeError, ValueError, TypeError, np.linalg.LinAlgError) as e:
        message = f'{type(e).__name__}: {e}'
        warnings.warn(f'fit failed for {y_var}: {message}')

    # --- output ---
    data_vars = {}
    coord_vars = {}
    attrs = {'fit_type': fit_type, 'tie': str(tie), 'fix': str(fix), 'fit_message': message}

    for name in PARAMS:
        data_vars[f'{name} ({y_var})'] = ((), p[name])
        data_vars[f'{name} ({y_var}) Variance'] = ((), err[name])
    data_vars[f'Fit Success ({y_var})'] = ((), success)

    # NaN parameters give a NaN surface automatically
    X1fit, X2fit = np.meshgrid(x1fit, x2fit, indexing='ij')
    yfit = _model(X1fit, X2fit, p, trig)

    x1_fit_name = x1_var + f' ({y_var} fit)'
    x2_fit_name = x2_var + f' ({y_var} fit)'
    coord_vars[x1_fit_name] = x1fit
    coord_vars[x2_fit_name] = x2fit

    dims = measurement[y_var].dims
    if x1_var in dims and x2_var in dims and dims.index(x2_var) < dims.index(x1_var):
        data_vars[y_var + ' (fit)'] = ((x2_fit_name, x1_fit_name), yfit.T)
    else:
        data_vars[y_var + ' (fit)'] = ((x1_fit_name, x2_fit_name), yfit)

    return data_vars, coord_vars, attrs



######################################
### Tempearture Integration ##########
######################################

def temp_integrate(meas, var, temp_var='Temperature (K)'):
    '''
    Given a measurement, cumulatively integrate var along T.
    '''

    mod_meas = meas.copy()

    temps = mod_meas[temp_var].data
    x = mod_meas[var].data
    #offset = np.mean(mod_meas[var].sel({temp_var:slice(temps[-3],temps[-1])}).data)
    #x = x - offset
    x_int = -sp.integrate.cumulative_trapezoid(x, temps, initial=0)
    x_int = x_int - x_int[-1]

    mod_meas[f'{var} T integrated'] = ((temp_var), x_int)
        
    return mod_meas

def temp_integrate_multivar(meas, var, othervar, temp_var='Temperature (K)', varname=None):
    '''
    Given a measurement, cumulatively integrate var along T. Works for variables which are functions of various coordinates
    '''

    if varname is None:
        varname = f'{var} T integrated'

    mod_meas = meas.copy()
    othervals = mod_meas[othervar].data
    var_dims = mod_meas[var].dims
    pol_idx = list(var_dims).index(othervar)

    x_int2d = np.zeros_like(mod_meas[var])
    for ii, val in enumerate(othervals):

        temps = mod_meas[temp_var].data
        x = mod_meas[var].sel({othervar:val}).data
        offset = mod_meas[var].sel({othervar:val, temp_var:temps[-1]}).data
        x = x - offset
        x_int = np.flip(sp.integrate.cumulative_trapezoid(np.flip(x), np.flip(temps), initial=0))
        #x_int = x_int - x_int[-1]

        if pol_idx==0:
            x_int2d[ii,:] = x_int
        else:
            x_int2d[:,ii] = x_int

    mod_meas[varname] = (var_dims, x_int2d)

    return mod_meas

def temp_integrate_polarization(meas, var, temp_var='Temperature (K)'):
    '''
    Same as above but handles variables that depends on Polarization. 
    '''

    mod_meas = meas.copy()
    polarizations = mod_meas['Polarization Angle (deg)'].data
    var_dims = mod_meas[var].dims
    pol_idx = list(var_dims).index('Polarization Angle (deg)')

    x_int2d = np.zeros_like(mod_meas[var])
    for ii, pol in enumerate(polarizations):

        temps = mod_meas[temp_var].data
        x = mod_meas[var].sel({'Polarization Angle (deg)':pol}).data
        #offset = np.mean(mod_meas[var].sel({'Polarization Angle (deg)':pol, temp_var:slice(temps[-3],temps[-1])}).data)
        #x = x - offset
        x_int = -sp.integrate.cumulative_trapezoid(x, temps, initial=0)
        x_int = x_int - x_int[-1]
        if pol_idx==0:
            x_int2d[ii,:] = x_int
        else:
            x_int2d[:,ii] = x_int

    mod_meas[f'{var} T integrated'] = (var_dims, x_int2d)

    return mod_meas

###############
### Helpers ###
###############

def redefine_fit_angles(params):
    '''
    helper function for fit_birefringence()
    a2, phi2, a1, phi1, b
    '''
    if params[0]<0:
            params[0]=-params[0]
            params[1]=params[1]+180/4
    #postive amplitude 2theta
    if params[2]<0:
        params[2]=-params[2]
        params[3]=params[3]+180/2
    while params[1]>90:
        params[1]=params[1]-90
    while params[1]<0:
        params[1]=params[1]+90
    while params[3]<0:
        params[3]=params[3]+180
    while params[3]>180:
        params[3]=params[3]-180
    return params

def redefine_fit_angles_2(params):
    '''
    helper function for fit_birefringence_2()
    a1, phi1, b
    '''
    #postive amplitude 2theta
    if params[0]<0:
        params[0]=-params[0]
        params[1]=params[1]+180/2
    while params[1]<0:
        params[1]=params[1]+180
    while params[1]>180:
        params[1]=params[1]-180
    return params

def make_angles_continuous(angles, direction=1):
    '''
    smooths out angles such that they are more continuous by picking equivalent angles that are nearest to last point
    '''
    if direction==-1:
        angles = np.flip(angles)
    curr_ang = angles[0]
    new_angles = np.zeros_like(angles)
    for ii, ang in enumerate(angles):
        new_angs = np.array([ang, ang+180, ang-180])
        keep_idx = np.argmin(np.abs(new_angs-curr_ang))
        new_angles[ii] = new_angs[keep_idx]
        curr_ang = new_angs[keep_idx]
    if direction==-1:
        new_angles = np.flip(new_angles)
    return new_angles

############################################
### Time domain decayed exponential fits ###
############################################

def fit_ndecays(x, y, n, params0=None, bounds=None, kwargs_dict={}, method='least_squares'):
    '''

    '''
    if params0==None:
        A0 = np.array([y[np.argmax(np.abs(y))]/n for i in range(n)])
        tau0 = np.array([np.mean(x) for i in range(n)])
        c0 = np.array([0])
        params0 = np.concatenate([A0, tau0, c0])
    if bounds==None:
        upper_A = np.array([np.inf for i in range(n)])
        upper_tau = np.array([np.inf for i in range(n)])
        upper_c = np.array([np.inf])
        lower_A = np.array([-np.inf for i in range(n)])
        lower_tau = np.array([0 for i in range(n)])
        lower_c = np.array([-np.inf])
        upper_bounds=np.concatenate([upper_A, upper_tau, upper_c])
        lower_bounds=np.concatenate([lower_A, lower_tau, lower_c])
        bounds = (lower_bounds, upper_bounds)
    lower_bounds, upper_bounds = bounds
    bounds_minimize = [(lower_bounds[ii], upper_bounds[ii]) for ii in range(len(lower_bounds))]

    
    # execute fit
    f = ff.n_decays(n)
    if method=='least_squares':
        res_lsq = opt.least_squares(residual_ndecays, params0, bounds=bounds, args=(x, y, f), **kwargs_dict)
        opt_params_flattened = res_lsq.x
        try:
            J = res_lsq.jac
            cov = np.linalg.inv(J.T.dot(J))*(res_lsq.fun.T @ res_lsq.fun)/ (res_lsq.fun.size - res_lsq.x.size)
            var_flattened = np.sqrt(np.diagonal(cov))
        except:
            print('singular matrix found')
            var_flattened = opt_params_flattened

    # evaluate fit and guess over x
    x_fit = np.linspace(x[0], x[-1], 1000)
    y_fit = f(x_fit, opt_params_flattened)
    y_guess = f(x_fit, params0)

    # unflatten params for return
    A = opt_params_flattened[0:n]
    tau = opt_params_flattened[n:2*n]
    c = opt_params_flattened[-1]
    var_A = var_flattened[0:n]
    var_tau = var_flattened[n:2*n]
    var_c = var_flattened[-1]
    opt_params = [A, tau, c]
    var = [var_A, var_tau, var_c]

    return opt_params, var, x_fit, y_fit, y_guess

def residual_ndecays(params, x, y, f):
    '''
    computes residual for ndamped oscillators and 
    '''
    y_computed = f(x, params)
    return np.abs(y - y_computed)

##########################################
### Time domain damped oscillator fits ###
###############s##########################

def fit_ndamped(x, ys, n_damped, n_over_damped, params0=None, bounds=None, freq_bounds=None, normalize=False, kwargs_dict={}, method='least_squares'):
    '''
    given xdata and a set of y datas, simulatneously fits the ys to same set of frequencies with other paramters variable.
    params are in the form [freqs, damps, c1, amps1, phis1 ..., cn, ampsn, phisn]
    '''
    # setup 
    if type(ys) is not list:
        ys = [ys]
    n_sets = len(ys)
    n_freqs = n_damped + n_over_damped

    if params0==None:
        freqs0 = np.array([100/np.max(x) for i in range(n_freqs)])
        damps0 = np.array([2/np.max(x) for i in range(n_freqs)])
        cs0 = np.array([0]*n_sets)
        d_amps0 = np.array([[np.max(ys[j]) for i in range(n_damped)] for j in range(n_sets)])
        d_phis0 = np.array([[0 for i in range(n_damped)] for j in range(n_sets)])
        od_amps1 = np.array([[np.max(ys[j]) for i in range(n_over_damped)] for j in range(n_sets)])
        od_amps2 = np.array([[0 for i in range(n_over_damped)] for j in range(n_sets)])
        params0=[freqs0, damps0, cs0, d_amps0, d_phis0, od_amps1, od_amps2]
    if bounds==None:
        if freq_bounds==None:
            upper_freqs = np.array([np.inf for i in range(n_freqs)])
            lower_freqs = np.array([0 for i in range(n_freqs)])
        else:
            lower_freqs = freq_bounds[0]
            upper_freqs = freq_bounds[1]
        upper_damps = np.array([np.inf for i in range(n_freqs)])
        upper_cs = np.array([np.inf]*n_sets)
        upper_d_amps = np.array([[np.inf for i in range(n_damped)] for j in range(n_sets)])
        upper_d_phis = np.array([[2*np.pi for i in range(n_damped)] for j in range(n_sets)])
        upper_od_amps1 = np.array([[np.inf for i in range(n_over_damped)] for j in range(n_sets)])
        upper_od_amps2 = np.array([[np.inf for i in range(n_over_damped)] for j in range(n_sets)])
        upper_bounds=flatten_params([upper_freqs, upper_damps, upper_cs, upper_d_amps, upper_d_phis, upper_od_amps1, upper_od_amps2])
        lower_damps = np.array([0 for i in range(n_freqs)])
        lower_cs = np.array([-np.inf]*n_sets)
        lower_d_amps = np.array([[0 for i in range(n_damped)] for j in range(n_sets)])
        lower_d_phis = np.array([[0 for i in range(n_damped)] for j in range(n_sets)])
        lower_od_amps1 = np.array([[0 for i in range(n_over_damped)] for j in range(n_sets)])
        lower_od_amps2 = np.array([[0 for i in range(n_over_damped)] for j in range(n_sets)])
        lower_bounds=flatten_params([lower_freqs, lower_damps, lower_cs, lower_d_amps, lower_d_phis, lower_od_amps1, lower_od_amps2])
        bounds = (lower_bounds, upper_bounds)

    # package bounds
    lower_freqs, lower_damps, lower_cs, lower_d_amps, lower_d_phis, lower_od_amps1, lower_od_amps2 = bounds[0]
    upper_freqs, upper_damps, upper_cs, upper_d_amps, upper_d_phis, upper_od_amps1, upper_od_amps2 = bounds[1]
    upper_bounds=flatten_params([upper_freqs, upper_damps, upper_cs, upper_d_amps, upper_d_phis, upper_od_amps1, upper_od_amps2])
    lower_bounds=flatten_params([lower_freqs, lower_damps, lower_cs, lower_d_amps, lower_d_phis, lower_od_amps1, lower_od_amps2])
    bounds = (lower_bounds, upper_bounds)
    bounds_minimize = [(lower_bounds[ii], upper_bounds[ii]) for ii in range(len(lower_bounds))]

    # normalize ys to fit on equal footing:
    if normalize==True:
        norm_ys = np.array([np.max(np.abs(y)) for y in ys])
        ys = [y/np.max(np.abs(y)) for y in ys]
        norm_ys_d = np.array([norm_ys for i in range(n_damped)]).transpose()
        norm_ys_od = np.array([norm_ys for i in range(n_over_damped)]).transpose()

        params0_nonorm = params0.copy()
        freqs0, damps0, cs0, d_amps0, d_phis0, od_amps01, od_amps02 = params0
        cs0 = cs0/norm_ys_d
        d_amps0 = d_amps0/norm_ys_d
        od_amps01 = od_amps01/norm_ys_od
        od_amps02 = od_amps02/norm_ys_od
        params0=[freqs0, damps0, cs0, d_amps0, d_phis0, od_amps01, od_amps02]

        lower_bounds, upper_bounds = bounds
        lower_freqs, lower_damps, lower_cs, lower_d_amps, lower_d_phis, lower_od_amps1, lower_od_amps2 = unflatten_params(lower_bounds, n_damped, n_over_damped, n_sets)
        upper_freqs, upper_damps, upper_cs, upper_d_amps, upper_d_phis, upper_od_amps1, upper_od_amps2 = unflatten_params(upper_bounds, n_damped, n_over_damped, n_sets)
        lower_cs = lower_cs/norm_ys_d
        lower_d_amps = lower_d_amps/norm_ys_d
        lower_od_amps1 = lower_od_amps1/norm_ys_od
        lower_od_amps2 = lower_od_amps2/norm_ys_od
        upper_cs = upper_cs/norm_ys_d
        upper_d_amps = upper_d_amps/norm_ys_d
        upper_od_amps1 = upper_od_amps1/norm_ys_od
        upper_od_amps2 = upper_od_amps2/norm_ys_od
        lower_bounds = flatten_params([lower_freqs, lower_damps, lower_d_amps, lower_d_phis, lower_od_amps1, lower_od_amps2])
        upper_bounds=flatten_params([upper_freqs, upper_damps, upper_d_amps, upper_d_phis, upper_od_amps1, upper_od_amps2])
        bounds = (lower_bounds, upper_bounds)

    
    # flatten params and execute fit
    params0_flattened = flatten_params(params0)
    params0_packed = pack_params(params0_flattened, n_freqs, n_sets)
    n_params = len(params0_packed)
    fosc = ff.ndamped_osc(n_damped, n_over_damped)
    if method=='least_squares':
        res_lsq = opt.least_squares(residual_ndamped, params0_flattened, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), **kwargs_dict)
        opt_params_flattened = res_lsq.x
        try:
            J = res_lsq.jac
            cov = np.linalg.inv(J.T.dot(J))*(res_lsq.fun.T @ res_lsq.fun)/ (res_lsq.fun.size - res_lsq.x.size)
            var_flattened = np.sqrt(np.diagonal(cov))
        except:
            print('singular matrix found')
            var_flattened = opt_params_flattened
    elif method=='dual_annealing':
        res = opt.dual_annealing(cost_ndamped, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), x0=params0_flattened, **kwargs_dict)
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened
    elif method=='differential_evolution':
        res = opt.differential_evolution(cost_ndamped, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), x0=params0_flattened, **kwargs_dict)
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened
    elif method=='basinhopping':
        res = opt.basinhopping(cost_ndamped, params0_flattened, minimizer_kwargs=dict(bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params)))
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened
    elif method=='shgo':
        res = opt.shgo(cost_ndamped, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), **kwargs_dict)
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened

    # renormalize ys
    if normalize==True:
        opt_params = unflatten_params(opt_params_flattened, n_damped, n_over_damped, n_sets)
        var = unflatten_params(var_flattened, n_damped, n_over_damped, n_sets)
        freqs, damps, cs, d_amps, d_phis, od_amps1, od_amps2 = opt_params
        var_freqs, var_damps, var_cs, var_d_amps, var_d_phis, var_od_amps1, var_od_amps2 = var
        cs = np.array([cs[i]*norm_ys[i] for i in range(n_sets)])
        d_amps = np.array([d_amps[i]*norm_ys[i] for i in range(n_sets)])
        od_amps1 = np.array([od_amps1[i]*norm_ys[i] for i in range(n_sets)])
        od_amps2 = np.array([od_amps2[i]*norm_ys[i] for i in range(n_sets)])
        var_cs = np.array([var_cs[i]*norm_ys[i] for i in range(n_sets)])
        var_d_amps = np.array([var_d_amps[i]*norm_ys[i] for i in range(n_sets)])
        var_od_amps1 = np.array([var_od_amps1[i]*norm_ys[i] for i in range(n_sets)])
        var_od_amps2 = np.array([var_od_amps2[i]*norm_ys[i] for i in range(n_sets)])
        opt_params = [freqs, damps, cs, d_amps, d_phis, od_amps1, od_amps2]
        var = [var_freqs, var_damps, var_cs, var_d_amps, var_d_phis, var_od_amps1, var_od_amps2]
        opt_params_flattened = flatten_params(opt_params)
        var_flattened = flatten_params(var)

    # evaluate fit and guess over x
    opt_params_packed = pack_params(opt_params_flattened, n_freqs, n_sets)
    x_fit = np.linspace(x[0], x[-1], 1000)
    ys_fit = [fosc(x_fit, opt_params_packed[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    ys_guess = [fosc(x_fit, params0_packed[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]

    # unflatten params for return
    opt_params = unflatten_params(opt_params_flattened, n_damped, n_over_damped, n_sets)
    var = unflatten_params(var_flattened, n_damped, n_over_damped, n_sets)

    return opt_params, var, x_fit, ys_fit, ys_guess

def flatten_params(params):
    '''
    take parameters made for fit and pack them for residual function. params are in the form

    params = [[freqs], [damps], [cs], [[d_amps]], [[d_phis], [[od_amps]], [[od_phis]]
    
    and outputs (given n frequencies and m sets)

    params = [f1,..,fn,damps1,...,dampsn,c11,d_amp11,d_phi11,...,od_amp11, od_phi11,c12,...,d_phimn]

    as a numpy array
    '''

    freqs, damps, cs, d_amps, d_phis, od_amps, od_phis = params
    n_sets = len(cs)
    n_damped = len(d_amps[0])
    n_over_damped = len(od_amps[0])
    flattened_params = [f for f in freqs]+[d for d in damps]
    for i in range(n_sets):
        set_params = [cs[i]]
        for j in range(n_damped):
            set_params += [d_amps[i][j], d_phis[i][j]]
        for j in range(n_over_damped):
            set_params += [od_amps[i][j], od_phis[i][j]]
        flattened_params+=set_params
    return np.array(flattened_params)

def pack_params(params, n_freqs, n_sets):
    '''
    take flattened parameters made for fit and pack them for residual function. params are in the form

    params = [f1,..,fn,damps1,...,dampsn,c11,d_amp11,d_phi11,...,od_amp11, od_phi11,c12,...,d_phimn]
    
    and outputs

    params = [c1,f1,damps1,amp11,phi11,...,fn,dampsn,amps1n, phis1n, c2, f1, damps1, amp21, phis21,....,fn, dampsn, ampsdn, phisdn]

    '''
    nsetparams = 4*n_freqs+1
    packed_params = np.zeros(n_sets*nsetparams)
    for i in range(n_sets):
        packed_params[i*nsetparams] = params[2*n_freqs+i*(1+2*n_freqs)] # c
        for j in range(n_freqs):
            packed_params[i*nsetparams+4*j+1] = params[j]
            packed_params[i*nsetparams+4*j+2] = params[n_freqs+j]
            packed_params[i*nsetparams+4*j+3] = params[2*n_freqs+i*(1+2*n_freqs)+2*j+1]
            packed_params[i*nsetparams+4*j+4] = params[2*n_freqs+i*(1+2*n_freqs)+2*j+2]
    return np.array(packed_params)

def unflatten_params(params, n_damped, n_over_damped, n_sets):
    '''
    unpacks parameters back into original form, ie from 
    
    params = [f1,..,fn,damps1,...,dampsn,c11,d_amp11,d_phi11,...,od_amp11, od_phi11,c12,...,d_phimn]

    to 

    params = [[freqs], [damps], [cs], [[d_amps]], [[d_phis], [[od_amps]], [[od_phis]]
    '''

    n_freqs = n_damped + n_over_damped
    freqs = params[:n_freqs]
    damps = params[n_freqs:2*n_freqs]
    cs = [params[2*n_freqs+i*(1+2*n_freqs)] for i in range(n_sets)]
    d_amps = [[params[2*n_freqs+i*(1+2*n_freqs)+1+2*j] for j in range(n_damped)] for i in range(n_sets)]
    d_phis = [[params[2*n_freqs+i*(1+2*n_freqs)+1+2*j+1] for j in range(n_damped)] for i in range(n_sets)]
    od_amps = [[params[2*n_freqs+i*(1+2*n_freqs)+1+2*n_damped+2*j] for j in range(n_over_damped)] for i in range(n_sets)]
    od_phis = [[params[2*n_freqs+i*(1+2*n_freqs)+1+2*n_damped+2*j+1] for j in range(n_over_damped)] for i in range(n_sets)]
    unflattened_params = [np.array(freqs), np.array(damps), np.array(cs), np.array(d_amps), np.array(d_phis), np.array(od_amps), np.array(od_phis)]
    return unflattened_params

def residual_ndamped(params, x, ys, fosc, n_freqs, n_sets, n_params):
    '''
    computes residual for ndamped oscillators and 
    '''
    params = pack_params(params, n_freqs, n_sets)
    ys_computed = [fosc(x, params[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    y = np.concatenate(ys)
    y_computed = np.concatenate(ys_computed)
    return np.abs(y - y_computed)

def cost_ndamped(params, x, ys, fosc, n_freqs, n_sets, n_params):
    '''
    computes residual for ndamped oscillators and 
    '''
    params = pack_params(params, n_freqs, n_sets)
    ys_computed = [fosc(x, params[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    y = np.concatenate(ys)
    y_computed = np.concatenate(ys_computed)
    residual = y - y_computed
    return np.sum(residual**2)

def compute_ndamped_nsets(fosc, x, params, n_damped, n_over_damped, n_sets):
    n_freqs = n_damped+n_over_damped
    params = flatten_params(params)
    params = pack_params(params, n_freqs, n_sets)
    n_params = len(params)
    return [fosc(x, params[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]

##################################
### FFT damped oscillator fits ###
###############s##################

def fit_fft_ndamped(x, ys, n_damped, n_over_damped, params0=None, bounds=None, freq_bounds=None, normalize=False, kwargs_dict={}, method='least_squares'):
    '''
    given xdata and a set of y datas, simulatneously fits the ys to same set of frequencies with other paramters variable.
    params are in the form [freqs, c1, other_params1, ..., cn, other_params2]
    '''
    # setup 
    if type(ys) is not list:
        ys = [ys]
    n_sets = len(ys)
    n_freqs = n_damped + n_over_damped

    if params0==None:
        freqs0 = np.array([100/np.max(x) for i in range(n_freqs)])
        damps0 = np.array([2/np.max(x) for i in range(n_freqs)])
        d_amps0 = np.array([[np.real(np.max(ys[j])) for i in range(n_damped)] for j in range(n_sets)])
        d_phis0 = np.array([[0 for i in range(n_damped)] for j in range(n_sets)])
        od_amps01 = np.array([[np.real(np.max(ys[j])) for i in range(n_over_damped)] for j in range(n_sets)])
        od_amps02 = np.array([[0 for i in range(n_over_damped)] for j in range(n_sets)])
        params0=[freqs0, damps0, d_amps0, d_phis0, od_amps01, od_amps02]
    if bounds==None:
        if freq_bounds==None:
            upper_freqs = np.array([np.inf for i in range(n_freqs)])
            lower_freqs = np.array([0 for i in range(n_freqs)])
        else:
            lower_freqs = freq_bounds[0]
            upper_freqs = freq_bounds[1]
        upper_damps = np.array([np.inf for i in range(n_freqs)])
        upper_d_amps = np.array([[np.inf for i in range(n_damped)] for j in range(n_sets)])
        upper_d_phis = np.array([[2*np.pi for i in range(n_damped)] for j in range(n_sets)])
        upper_od_amps1 = np.array([[np.inf for i in range(n_over_damped)] for j in range(n_sets)])
        upper_od_amps2 = np.array([[np.inf for i in range(n_over_damped)] for j in range(n_sets)])
        upper_bounds=flatten_params_fft([upper_freqs, upper_damps, upper_d_amps, upper_d_phis, upper_od_amps1, upper_od_amps2])
        lower_damps = np.array([0 for i in range(n_freqs)])
        lower_d_amps = np.array([[0 for i in range(n_damped)] for j in range(n_sets)])
        lower_d_phis = np.array([[0 for i in range(n_damped)] for j in range(n_sets)])
        lower_od_amps1 = np.array([[0 for i in range(n_over_damped)] for j in range(n_sets)])
        lower_od_amps2 = np.array([[0 for i in range(n_over_damped)] for j in range(n_sets)])
        lower_bounds=flatten_params_fft([lower_freqs, lower_damps, lower_d_amps, lower_d_phis, lower_od_amps1, lower_od_amps2])
        bounds = (lower_bounds, upper_bounds)

    # package bounds
    lower_freqs, lower_damps, lower_d_amps, lower_d_phis, lower_od_amps1, lower_od_amps2 = bounds[0]
    upper_freqs, upper_damps, upper_d_amps, upper_d_phis, upper_od_amps1, upper_od_amps2 = bounds[1]
    upper_bounds=flatten_params_fft([upper_freqs, upper_damps, upper_d_amps, upper_d_phis, upper_od_amps1, upper_od_amps2])
    lower_bounds=flatten_params_fft([lower_freqs, lower_damps, lower_d_amps, lower_d_phis, lower_od_amps1, lower_od_amps2])
    bounds = (lower_bounds, upper_bounds)
    bounds_minimize = [(lower_bounds[ii], upper_bounds[ii]) for ii in range(len(lower_bounds))]

    # normalize ys to fit on equal footing:
    if normalize==True:
        norm_ys = np.array([np.max(np.abs(y)) for y in ys])
        ys = [y/np.max(np.abs(y)) for y in ys]
        norm_ys_d = np.array([norm_ys for i in range(n_damped)]).transpose()
        norm_ys_od = np.array([norm_ys for i in range(n_over_damped)]).transpose()

        params0_nonorm = params0.copy()
        freqs0, damps0, d_amps0, d_phis0, od_amps01, od_amps02 = params0
        d_amps0 = d_amps0/norm_ys_d
        od_amps01 = od_amps01/norm_ys_od
        od_amps02 = od_amps02/norm_ys_od
        params0=[freqs0, damps0, d_amps0, d_phis0, od_amps01, od_amps02]

        lower_bounds, upper_bounds = bounds
        lower_freqs, lower_damps, lower_d_amps, lower_d_phis, lower_od_amps1, lower_od_amps2 = unflatten_params_fft(lower_bounds, n_damped, n_over_damped, n_sets)
        upper_freqs, upper_damps, upper_d_amps, upper_d_phis, upper_od_amps1, upper_od_amps2 = unflatten_params_fft(upper_bounds, n_damped, n_over_damped, n_sets)
        lower_d_amps = lower_d_amps/norm_ys_d
        lower_od_amps1 = lower_od_amps1/norm_ys_od
        lower_od_amps2 = lower_od_amps2/norm_ys_od
        upper_d_amps = upper_d_amps/norm_ys_d
        upper_od_amps1 = upper_od_amps1/norm_ys_od
        upper_od_amps2 = upper_od_amps2/norm_ys_od
        lower_bounds = flatten_params_fft([lower_freqs, lower_damps, lower_d_amps, lower_d_phis, lower_od_amps1, lower_od_amps2])
        upper_bounds=flatten_params_fft([upper_freqs, upper_damps, upper_d_amps, upper_d_phis, upper_od_amps1, upper_od_amps2])
        bounds = (lower_bounds, upper_bounds)

    # flatten params and execute fit
    params0_flattened = flatten_params_fft(params0)
    params0_packed = pack_params_fft(params0_flattened, n_freqs, n_sets)
    n_params = len(params0_packed)
    fosc = ff.FFT_ndamped_osc(n_damped, n_over_damped)
    if method=='least_squares':
        res_lsq = opt.least_squares(residual_fft_ndamped, params0_flattened, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), **kwargs_dict)
        opt_params_flattened = res_lsq.x
        try:
            J = res_lsq.jac
            cov = np.linalg.inv(J.T.dot(J))*(res_lsq.fun.T @ res_lsq.fun)/ (res_lsq.fun.size - res_lsq.x.size)
            var_flattened = np.sqrt(np.diagonal(cov))
        except:
            print('singular matrix found')
            var_flattened = opt_params_flattened
    elif method=='dual_annealing':
        res = opt.dual_annealing(cost_fft_ndamped, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), x0=params0_flattened, **kwargs_dict)
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened
    elif method=='differential_evolution':
        res = opt.differential_evolution(cost_fft_ndamped, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), x0=params0_flattened, **kwargs_dict)
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened
    elif method=='basinhopping':
        res = opt.basinhopping(cost_fft_ndamped, params0_flattened, minimizer_kwargs=dict(bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params)))
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened
    elif method=='shgo':
        res = opt.shgo(cost_fft_ndamped, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), **kwargs_dict)
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened

    # renormalize ys
    if normalize==True:
        opt_params = unflatten_params_fft(opt_params_flattened, n_damped, n_over_damped, n_sets)
        var = unflatten_params_fft(var_flattened, n_damped, n_over_damped, n_sets)
        freqs, damps, d_amps, d_phis, od_amps1, od_amps2 = opt_params
        var_freqs, var_damps, var_d_amps, var_d_phis, var_od_amps1, var_od_amps2 = var
        d_amps = np.array([d_amps[i]*norm_ys[i] for i in range(n_sets)])
        od_amps1 = np.array([od_amps1[i]*norm_ys[i] for i in range(n_sets)])
        od_amps2 = np.array([od_amps2[i]*norm_ys[i] for i in range(n_sets)])
        var_d_amps = np.array([var_d_amps[i]*norm_ys[i] for i in range(n_sets)])
        var_od_amps1 = np.array([var_od_amps1[i]*norm_ys[i] for i in range(n_sets)])
        var_od_amps2 = np.array([var_od_amps2[i]*norm_ys[i] for i in range(n_sets)])
        opt_params = [freqs, damps, d_amps, d_phis, od_amps1, od_amps2]
        var = [var_freqs, var_damps, var_d_amps, var_d_phis, var_od_amps1, var_od_amps2]
        opt_params_flattened = flatten_params_fft(opt_params)
        var_flattened = flatten_params_fft(var)

    # evaluate fit and guess over x
    opt_params_packed = pack_params_fft(opt_params_flattened, n_freqs, n_sets)
    n_params = len(opt_params_packed)
    x_fit = np.linspace(x[0], x[-1], 1000)
    ys_fit = [fosc(x_fit, opt_params_packed[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    ys_guess = [fosc(x_fit, params0_packed[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]

    # unflatten params for return
    opt_params = unflatten_params_fft(opt_params_flattened, n_damped, n_over_damped, n_sets)
    var = unflatten_params_fft(var_flattened, n_damped, n_over_damped, n_sets)

    return opt_params, var, x_fit, ys_fit, ys_guess

def flatten_params_fft(params):
    '''
    take parameters made for fit and pack them for residual function. params are in the form

    params = [[freqs], [damps], [cs], [[d_amps]], [[d_phis], [[od_amps]], [[od_phis]]
    
    and outputs (given n frequencies and m sets)

    params = [f1,..,fn,damps1,...,dampsn,c11,d_amp11,d_phi11,...,od_amp11, od_phi11,c12,...,d_phimn]

    as a numpy array
    '''

    freqs, damps, d_amps, d_phis, od_amps1, od_amps2 = params
    n_sets = len(d_amps)
    n_damped = len(d_amps[0])
    n_over_damped = len(od_amps1[0])
    flattened_params = [f for f in freqs]+[d for d in damps]
    for i in range(n_sets):
        set_params = []
        for j in range(n_damped):
            set_params += [d_amps[i][j], d_phis[i][j]]
        for j in range(n_over_damped):
            set_params += [od_amps1[i][j], od_amps2[i][j]]
        flattened_params+=set_params
    return np.array(flattened_params)

def pack_params_fft(params, n_freqs, n_sets):
    '''
    take flattened parameters made for fit and pack them for residual function. params are in the form

    params = [f1,..,fn,damps1,...,dampsn,c11,d_amp11,d_phi11,...,od_amp11, od_phi11,c12,...,d_phimn]
    
    and outputs

    params = [c1,f1,damps1,amp11,phi11,...,fn,dampsn,amps1n, phis1n, c2, f1, damps1, amp21, phis21,....,fn, dampsn, ampsdn, phisdn]

    '''
    nsetparams = 4*n_freqs
    packed_params = np.zeros(n_sets*nsetparams)
    for i in range(n_sets):
        for j in range(n_freqs):
            packed_params[i*nsetparams+4*j] = params[j]
            packed_params[i*nsetparams+4*j+1] = params[n_freqs+j]
            packed_params[i*nsetparams+4*j+2] = params[2*n_freqs+i*(2*n_freqs)+2*j]
            packed_params[i*nsetparams+4*j+3] = params[2*n_freqs+i*(2*n_freqs)+2*j+1]
    return np.array(packed_params)

def unflatten_params_fft(params, n_damped, n_over_damped, n_sets):
    '''
    unpacks parameters back into original form, ie from 
    
    params = [f1,..,fn,damps1,...,dampsn,c11,d_amp11,d_phi11,...,od_amp11, od_phi11,c12,...,d_phimn]

    to 

    params = [[freqs], [damps], [cs], [[d_amps]], [[d_phis], [[od_amps]], [[od_phis]]
    '''

    n_freqs = n_damped + n_over_damped
    freqs = params[:n_freqs]
    damps = params[n_freqs:2*n_freqs]
    d_amps = [[params[2*n_freqs+i*(2*n_freqs)+2*j] for j in range(n_damped)] for i in range(n_sets)]
    d_phis = [[params[2*n_freqs+i*(2*n_freqs)+2*j+1] for j in range(n_damped)] for i in range(n_sets)]
    od_amps1 = [[params[2*n_freqs+i*(2*n_freqs)+2*n_damped+2*j] for j in range(n_over_damped)] for i in range(n_sets)]
    od_amps2 = [[params[2*n_freqs+i*(2*n_freqs)+2*n_damped+2*j+1] for j in range(n_over_damped)] for i in range(n_sets)]
    unflattened_params = [np.array(freqs), np.array(damps), np.array(d_amps), np.array(d_phis), np.array(od_amps1), np.array(od_amps2)]
    return unflattened_params

def residual_fft_ndamped(params, x, ys, fosc, n_freqs, n_sets, n_params):
    '''
    computes residual for ndamped oscillators and 
    '''
    params = pack_params_fft(params, n_freqs, n_sets)
    ys_computed = [fosc(x, params[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    y = np.concatenate(ys)
    y_real, y_imag = np.real(y), np.imag(y)
    y_computed = np.concatenate(ys_computed)
    y_computed_real, y_computed_imag = np.real(y_computed), np.imag(y_computed)
    y_total = np.concatenate([y_real, y_imag])
    y_computed_total = np.concatenate([y_computed_real, y_computed_imag])
    return np.abs(y_total - y_computed_total)

def cost_fft_ndamped(params, x, ys, fosc, n_freqs, n_sets, n_params):
    '''
    computes residual for ndamped oscillators and 
    '''
    params = pack_params_fft(params, n_freqs, n_sets)
    ys_computed = [fosc(x, params[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    y = np.concatenate(ys)
    y_real, y_imag = np.real(y), np.imag(y)
    y_computed = np.concatenate(ys_computed)
    y_computed_real, y_computed_imag = np.real(y_computed), np.imag(y_computed)
    y_total = np.concatenate([y_real, y_imag])
    y_computed_total = np.concatenate([y_computed_real, y_computed_imag])
    residual = (y_total - y_computed_total)
    return np.sum(residual**2)

def compute_fft_ndamped_nsets(fosc, x, params, n_damped, n_over_damped, n_sets):
    n_freqs = n_damped+n_over_damped
    params = flatten_params_fft(params)
    params = pack_params_fft(params, n_freqs, n_sets)
    n_params = len(params)
    return [fosc(x, params[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]

############################################
### Power spectra damped oscillator fits ###
############################################

def fit_pow_ndamped(x, ys, n_damped, n_over_damped, params0=None, bounds=None, freq_bounds=None, normalize=False, kwargs_dict={}, method='least_squares'):
    '''
    fits for power spectrum (ie, ignores phase information)
    given xdata and a set of y datas, simulatneously fits the ys to same set of frequencies with other paramters variable.
    params are in the form [freqs, c1, other_params1, ..., cn, other_params2]
    '''
    # setup 
    if type(ys) is not list:
        ys = [ys]
    n_sets = len(ys)
    n_freqs = n_damped + n_over_damped

    if params0==None:
        freqs0 = np.array([100/np.max(x) for i in range(n_freqs)])
        damps0 = np.array([2/np.max(x) for i in range(n_freqs)])
        d_amps0 = np.array([[np.real(np.max(ys[j])) for i in range(n_damped)] for j in range(n_sets)])
        od_amps0 = np.array([[np.real(np.max(ys[j])) for i in range(n_over_damped)] for j in range(n_sets)])
        od_amps20 = np.array([[np.real(np.max(ys[j])) for i in range(n_over_damped)] for j in range(n_sets)])
        params0=[freqs0, damps0, d_amps0, od_amps0, od_amps20]
    if bounds==None:
        if freq_bounds==None:
            upper_freqs = np.array([np.inf for i in range(n_freqs)])
            lower_freqs = np.array([0 for i in range(n_freqs)])
        else:
            lower_freqs = freq_bounds[0]
            upper_freqs = freq_bounds[1]
        upper_damps = np.array([np.inf for i in range(n_freqs)])
        upper_d_amps = np.array([[np.inf for i in range(n_damped)] for j in range(n_sets)])
        upper_od_amps = np.array([[np.inf for i in range(n_over_damped)] for j in range(n_sets)])
        upper_od_amps2 = np.array([[np.inf for i in range(n_over_damped)] for j in range(n_sets)])
        upper_bounds=[upper_freqs, upper_damps, upper_d_amps, upper_od_amps, upper_od_amps2]
        lower_damps = np.array([0 for i in range(n_freqs)])
        lower_d_amps = np.array([[-np.inf for i in range(n_damped)] for j in range(n_sets)])
        lower_od_amps = np.array([[-np.inf for i in range(n_over_damped)] for j in range(n_sets)])
        lower_od_amps2 = np.array([[-np.inf for i in range(n_over_damped)] for j in range(n_sets)])
        lower_bounds=[lower_freqs, lower_damps, lower_d_amps, lower_od_amps, lower_od_amps2]
        bounds = (lower_bounds, upper_bounds)

    # package bounds
    lower_freqs, lower_damps, lower_d_amps, lower_od_amps, lower_od_amps2 = bounds[0]
    upper_freqs, upper_damps, upper_d_amps, upper_od_amps, upper_od_amps2 = bounds[1]
    upper_bounds=flatten_params_pow([upper_freqs, upper_damps, upper_d_amps, upper_od_amps, upper_od_amps2])
    lower_bounds=flatten_params_pow([lower_freqs, lower_damps, lower_d_amps, lower_od_amps, lower_od_amps2])
    bounds = (lower_bounds, upper_bounds)
    bounds_minimize = [(lower_bounds[ii], upper_bounds[ii]) for ii in range(len(lower_bounds))]

    # normalize ys to fit on equal footing:
    if normalize==True:
        norm_ys = np.array([np.max(np.abs(y)) for y in ys])
        ys = [y/np.max(np.abs(y)) for y in ys]
        norm_ys_d = np.array([norm_ys for i in range(n_damped)]).transpose()
        norm_ys_od = np.array([norm_ys for i in range(n_over_damped)]).transpose()

        params0_nonorm = params0.copy()
        freqs0, damps0, d_amps0, od_amps0, od_amps20 = params0
        d_amps0 = d_amps0/np.sqrt(norm_ys_d)
        od_amps0 = od_amps0/norm_ys_od
        od_amps20 = od_amps20/norm_ys_od
        params0=[freqs0, damps0, d_amps0, od_amps0, od_amps20]

        lower_bounds, upper_bounds = bounds
        lower_freqs, lower_damps, lower_d_amps, lower_od_amps, lower_od_amps2 = unflatten_params_pow(lower_bounds, n_damped, n_over_damped, n_sets)
        upper_freqs, upper_damps, upper_d_amps, upper_od_amps, upper_od_amps2 = unflatten_params_pow(upper_bounds, n_damped, n_over_damped, n_sets)
        lower_d_amps = lower_d_amps/np.sqrt(norm_ys_d)
        lower_od_amps = lower_od_amps/norm_ys_od
        lower_od_amps2 = lower_od_amps2/norm_ys_od
        upper_d_amps = upper_d_amps/np.sqrt(norm_ys_d)
        upper_od_amps = upper_od_amps/norm_ys_od
        upper_od_amps2 = upper_od_amps2/norm_ys_od
        lower_bounds = flatten_params_pow([lower_freqs, lower_damps, lower_d_amps, lower_od_amps, lower_od_amps2])
        upper_bounds=flatten_params_pow([upper_freqs, upper_damps, upper_d_amps, upper_od_amps, upper_od_amps2])
        bounds = (lower_bounds, upper_bounds)
            
    # flatten params and execute fit
    params0_flattened = flatten_params_pow(params0)
    params0_packed = pack_params_pow(params0_flattened, n_damped, n_over_damped, n_sets)
    n_params = len(params0_packed)
    fosc = ff.pow_ndamped_osc(n_damped, n_over_damped)
    if method=='least_squares':
        res_lsq = opt.least_squares(residualpowt_ndamped, params0_flattened, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), **kwargs_dict)
        opt_params_flattened = res_lsq.x
        try:
            J = res_lsq.jac
            cov = np.linalg.inv(J.T.dot(J))*(res_lsq.fun.T @ res_lsq.fun)/ (res_lsq.fun.size - res_lsq.x.size)
            var_flattened = np.sqrt(np.diagonal(cov))
        except:
            print('singular matrix found')
            var_flattened = opt_params_flattened
    elif method=='dual_annealing':
        res = opt.dual_annealing(cost_pow_ndamped, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), x0=params0_flattened, **kwargs_dict)
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened
    elif method=='differential_evolution':
        res = opt.differential_evolution(cost_pow_ndamped, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), x0=params0_flattened, **kwargs_dict)
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened
    elif method=='basinhopping':
        res = opt.basinhopping(cost_pow_ndamped, params0_flattened, minimizer_kwargs=dict(bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params)))
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened
    elif method=='shgo':
        res = opt.shgo(cost_pow_ndamped, bounds=bounds, args=(x, ys, fosc, n_freqs, n_sets, n_params), **kwargs_dict)
        opt_params_flattened = res.x
        var_flattened = opt_params_flattened
        print('singular matrix found')
        var_flattened = opt_params_flattened

    # renormalize ys
    if normalize==True:
        params0 = params0_nonorm
        params0_flattened = flatten_params_pow(params0)
        params0_packed = pack_params_pow(params0_flattened, n_damped, n_over_damped, n_sets)
        opt_params = unflatten_params_pow(opt_params_flattened, n_damped, n_over_damped, n_sets)
        var = unflatten_params_pow(var_flattened, n_damped, n_over_damped, n_sets)
        freqs, damps, d_amps, od_amps, od_phis = opt_params
        var_freqs, var_damps, var_d_amps, var_od_amps, var_od_phis = var
        d_amps = np.array([d_amps[i]*np.sqrt(norm_ys[i]) for i in range(n_sets)])
        od_amps = np.array([od_amps[i]*norm_ys[i] for i in range(n_sets)])
        var_d_amps = np.array([var_d_amps[i]*np.sqrt(norm_ys[i]) for i in range(n_sets)])
        var_od_amps = np.array([var_od_amps[i]*norm_ys[i] for i in range(n_sets)])
        opt_params = [freqs, damps, d_amps, od_amps, od_phis]
        var = [var_freqs, var_damps, var_d_amps, var_od_amps, var_od_phis]
        opt_params_flattened = flatten_params_pow(opt_params)
        var_flattened = flatten_params_pow(var)

    # evaluate fit and guess over x
    opt_params_packed = pack_params_pow(opt_params_flattened, n_damped, n_over_damped, n_sets)
    n_params = len(opt_params_packed)
    x_fit = np.linspace(x[0], x[-1], 1000)
    ys_fit = [fosc(x_fit, opt_params_packed[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    ys_guess = [fosc(x_fit, params0_packed[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]

    # unflatten params for return
    opt_params = unflatten_params_pow(opt_params_flattened, n_damped, n_over_damped, n_sets)
    var = unflatten_params_pow(var_flattened, n_damped, n_over_damped, n_sets)

    return opt_params, var, x_fit, ys_fit, ys_guess

def flatten_params_pow(params):
    '''
    take parameters made for fit and pack them for residual function. params are in the form

    params = [[freqs], [damps], [cs], [[d_amps]], [[d_phis], [[od_amps]], [[od_phis]]
    
    and outputs (given n frequencies and m sets)

    params = [f1,..,fn,damps1,...,dampsn,c11,d_amp11,d_phi11,...,od_amp11, od_phi11,c12,...,d_phimn]

    as a numpy array
    '''

    freqs, damps, d_amps, od_amps, od_phis = params
    n_sets = len(d_amps)
    n_damped = len(d_amps[0])
    n_over_damped = len(od_amps[0])
    flattened_params = [f for f in freqs]+[d for d in damps]
    for i in range(n_sets):
        set_params = []
        for j in range(n_damped):
            set_params += [d_amps[i][j]]
        for j in range(n_over_damped):
            set_params += [od_amps[i][j], od_phis[i][j]]
        flattened_params+=set_params
    return np.array(flattened_params)

def pack_params_pow(params, n_d, n_od, n_sets):
    '''
    take flattened parameters made for fit and pack them for residual function. params are in the form

    params = [f1,..,fn,damps1,...,dampsn,c11,d_amp11,d_phi11,...,od_amp11, od_phi11,c12,...,d_phimn]
    
    and outputs

    params = [c1,f1,damps1,amp11,phi11,...,fn,dampsn,amps1n, phis1n, c2, f1, damps1, amp21, phis21,....,fn, dampsn, ampsdn, phisdn]

    '''
    n_freqs = n_d + n_od
    nsetparams = 3*n_d + 4*n_od + 1
    nparams = nsetparams*n_sets
    packed_params = np.zeros(nparams)
    for i in range(n_sets):
        packed_params[i*nsetparams] = 0 # c
        for j in range(n_d):
            packed_params[i*nsetparams+3*j+1] = params[j]
            packed_params[i*nsetparams+3*j+2] = params[n_freqs+j]
            packed_params[i*nsetparams+3*j+3] = params[2*n_freqs+i*(n_d+2*n_od)+j]
        for j in range(n_od):
            packed_params[i*(nsetparams+3*n_d)+4*j+1] = params[j]
            packed_params[i*(nsetparams+3*n_d)+4*j+2] = params[n_freqs+j]
            packed_params[i*(nsetparams+3*n_d)+4*j+3] = params[2*n_freqs+i*(n_d+2*n_od)+2*j]
            packed_params[i*(nsetparams+3*n_d)+4*j+4] = params[2*n_freqs+i*(n_d+2*n_od)+2*j+1]
    return np.array(packed_params)

def unflatten_params_pow(params, n_damped, n_over_damped, n_sets):
    '''
    unpacks parameters back into original form, ie from 
    
    params = [f1,..,fn,damps1,...,dampsn,c11,d_amp11,d_phi11,...,od_amp11, od_phi11,c12,...,d_phimn]

    to 

    params = [[freqs], [damps], [cs], [[d_amps]], [[d_phis], [[od_amps]], [[od_phis]]
    '''

    n_freqs = n_damped + n_over_damped
    freqs = params[:n_freqs]
    damps = params[n_freqs:2*n_freqs]
    d_amps = [[params[2*n_freqs+i*(n_damped + 2*n_over_damped)+j] for j in range(n_damped)] for i in range(n_sets)]
    od_amps = [[params[2*n_freqs+i*(n_damped + 2*n_over_damped)+n_damped+2*j] for j in range(n_over_damped)] for i in range(n_sets)]
    od_phis = [[params[2*n_freqs+i*(n_damped + 2*n_over_damped)+n_damped+2*j+1] for j in range(n_over_damped)] for i in range(n_sets)]
    unflattened_params = [np.array(freqs), np.array(damps), np.array(d_amps), np.array(od_amps), np.array(od_phis)]
    return unflattened_params

def residual_pow_ndamped(params, x, ys, fosc, n_damped, n_over_damped, n_sets, n_params):
    '''
    computes residual for ndamped oscillators and 
    '''
    params = pack_params_pow(params, n_damped, n_over_damped, n_sets)
    ys_computed = [fosc(x, params[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    y = np.concatenate(ys)
    y_computed = np.concatenate(ys_computed)
    return np.abs(y - y_computed)

def cost_pow_ndamped(params, x, ys, fosc, n_damped, n_over_damped, n_sets, n_params):
    '''
    computes residual for ndamped oscillators and 
    '''
    params = pack_params_pow(params, n_damped, n_over_damped, n_sets)
    ys_computed = [fosc(x, params[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    y = np.concatenate(ys)
    y_computed = np.concatenate(ys_computed)
    residual = y - y_computed
    return np.sum(residual**2)

def compute_pow_ndamped_nsets(fosc, x, params, n_damped, n_over_damped, n_sets):
    params = flatten_params_pow(params)
    params = pack_params_pow(params, n_damped, n_over_damped, n_sets)
    n_params = len(params)
    return [fosc(x, params[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]

########################################
### Gaussian/Lorentzian peak fitting ### # hasn't been updated in a while, currently deprecated
########################################

def fit_npoly_npks(x, ys, npoly, npks, params0=None, peak_type=0, bounds=None, freq_bounds=None):
    '''
    given xdata and a set of y datas, simulatneously fits the ys to same set of frequencies with other paramters variable. polynomials can also be added to handle backgrounds.
    params are in the form [polyamps, freqs, widths, a1, a2, ..., an]
    '''
    # setup 
    if type(ys) is not list:
        ys = [ys]
    n_sets = len(ys)
    if params0==None:
        coeffs0 = np.array([[0 for i in range(npoly)] for j in range(n_sets)])
        freqs0 = np.array([100/np.max(x) for i in range(npks)])
        widths0 = np.array([2/np.max(x) for i in range(npks)])
        d_amps0 = np.array([[np.max(ys[j]) for i in range(npks)] for j in range(n_sets)])
        params0=[coeffs0, freqs0, widths0, d_amps0]
    if bounds==None:
        if freq_bounds==None:
            upper_freqs = np.array([np.inf for i in range(npks)])
            lower_freqs = np.array([0 for i in range(npks)])
        else:
            lower_freqs = freq_bounds[0]
            upper_freqs = freq_bounds[1]
        upper_coeffs = np.array([[np.inf for i in range(npoly)] for j in range(n_sets)])
        upper_widths = np.array([np.inf for i in range(npks)])
        upper_amps = np.array([[np.inf for i in range(npks)] for j in range(n_sets)])
        upper_bounds = flatten_params_npoly_npks([upper_coeffs, upper_freqs, upper_widths, upper_amps])
        lower_coeffs = np.array([[-np.inf for i in range(npoly)] for j in range(n_sets)])
        lower_widths = np.array([0 for i in range(npks)])
        lower_amps = np.array([[-np.inf for i in range(npks)] for j in range(n_sets)])
        lower_bounds = flatten_params_npoly_npks([lower_coeffs, lower_freqs, lower_widths, lower_amps])
        bounds = (lower_bounds, upper_bounds)

    # flatten params and execute fit
    params0_flattened = flatten_params_npoly_npks(params0)
    params0_packed = pack_params_npoly_npks(params0_flattened, npoly, npks, n_sets)
    n_params = len(params0_packed)
    f = ff.npoly_npk(npoly, npks, peak_type)
    res_lsq = opt.least_squares(residual_npoly_npks, params0_flattened, bounds=bounds, args=(x, ys, f, npoly, npks, n_sets, n_params))
    opt_params_flattened = res_lsq.x
    J = res_lsq.jac
    cov = np.linalg.inv(J.T.dot(J))
    var_flattened = np.sqrt(np.diagonal(cov))

    # evaluate fit and guess over x
    opt_params_packed = pack_params_npoly_npks(opt_params_flattened, npoly, npks, n_sets)
    x_fit = np.linspace(x[0], x[-1], 1000)
    ys_fit = [f(x_fit, *opt_params_packed[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    ys_guess = [f(x_fit, *params0_packed[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]

    # unflatten params for return
    opt_params = unflatten_params_npoly_npks(opt_params_flattened, npoly, npks, n_sets)
    var = unflatten_params_npoly_npks(var_flattened, npoly, npks, n_sets)

    return opt_params, var, x_fit, ys_fit, ys_guess

def flatten_params_npoly_npks(params):
    '''
    take parameters made for fit and pack them for residual function. params are in the form

    params = [[[polyamps]], [freqs], [widths]], [[amps]]]
    
    and outputs (given l polynomials n frequencies and m sets)

    params = [polyamp11,...,polyamp1l,...,polyampml,f1,..,fn,width1,...,widthn,amp11,...,amp1n,....ampmn]

    as a numpy array
    '''

    polyamps, freqs, widths, amps = params
    n_sets = len(amps)
    npoly = len(polyamps)
    npks = len(freqs)
    flattened_params = []
    for i in range(n_sets):
        flattened_params += [j for j in polyamps[i]]
    flattened_params+=[f for f in freqs]+[w for w in widths]
    for i in range(n_sets):
        flattened_params += [j for j in amps[i]]
    return np.array(flattened_params)

def pack_params_npoly_npks(params, npoly, npks, n_sets):
    '''
    take flattened parameters made for fit and pack them for residual function. params are in the form

    params = [polyamp11,...,polyamp1l,...,polyampml,f1,..,fn,width1,...,widthn,amp11,...,amp1n,....ampmn]
    
    and outputs

    params = [polyamp11,...polyamp1l, amp11, f1, width1,...,amp1n,fn,widthn,...,polyampm1,...polyampml,...ampmn, fn, widthn]

    '''
    nsetparams = npoly+3*npks
    packed_params = np.zeros(n_sets*nsetparams)
    for i in range(n_sets):
        packed_params[i*nsetparams:i*nsetparams+npoly] = params[i*npoly:(i+1)*npoly] # polyamps
        for j in range(npks):
            packed_params[i*nsetparams+npoly+3*j] = params[npoly*n_sets+j]
            packed_params[i*nsetparams+npoly+3*j+1] = params[npoly*n_sets+npks+j]
            packed_params[i*nsetparams+npoly+3*j+2] = params[npoly*n_sets+2*npks+i*npks+j]
    return np.array(packed_params)

def unflatten_params_npoly_npks(params, npoly, npks, n_sets):
    '''
    unpacks parameters back into original form, ie from 
    
    params = [polyamp11,...,polyamp1l,...,polyampml,f1,..,fn,width1,...,widthn,amp11,...,amp1n,....ampmn]

    to 

    params = [[[polyamps]], [freqs], [widths]], [[amps]]]
    '''
    polyamps = amps = np.array(params[:npoly*n_sets]).reshape((n_sets, npoly))
    freqs = np.array(params[npoly*n_sets:npoly*n_sets+npks])
    widths = np.array(params[npoly*n_sets+npks:npoly*n_sets+2*npks])
    amps = np.array(params[npoly*n_sets+2*npks:]).reshape((n_sets, npks))
    unflattened_params = [polyamps, freqs, widths, amps]
    return unflattened_params

def residual_npoly_npks(params, x, ys, f, npoly, npks, n_sets, n_params):
    '''
    computes residual for polynomials + peak
    '''
    params = pack_params_npoly_npks(params, npoly, npks, n_sets)
    ys_computed = [f(x, *params[i*int(n_params/n_sets):(i+1)*int(n_params/n_sets)]) for i in range(n_sets)]
    y = np.concatenate(ys)
    y_computed = np.concatenate(ys_computed)
    return np.abs(y - y_computed)