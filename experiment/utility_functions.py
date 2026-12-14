from orenstein_analysis.measurement import loader
from orenstein_analysis.measurement import process
from orenstein_analysis.measurement import helper
from orenstein_analysis.experiment import experiment_methods
import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

###
### conversion factors
###
d_mm_to_t_ps = (2/2.99e8)*(1e-3)*(1e12) # delay stage distance to time conversion
v_V_to_d_um_10x = 50*1.72/0.1 # galvo conversion
v_V_to_d_um_50x = 17.2/0.1 # galvo conversion

###
### Repository for commonly used functions
###

##
## add/set coordinates
##

def add_polarization(meas, polarization_offset=0, var='Angle 1 (deg)'):
    meas['Polarization Angle (deg)'] = 2*meas[var] + polarization_offset
    return meas

def add_coord_polarization(meas, polarization_offset=0):
    return process.add_dimensional_coordinates(meas, {'Polarization Angle (deg)':2*meas['Angle 1 (deg)']+polarization_offset})

def set_coord_polarization(meas, polarization_offset=0):
    return process.define_dimensional_coordinates(meas, {'Polarization Angle (deg)':2*meas['Angle 1 (deg)']+polarization_offset})

def add_polarization_corot(meas, polarization_offset=0):
    meas['Polarization Angle (deg)'] = 2*meas['Corotation Angle (deg)'] + polarization_offset
    return meas

def add_coord_corot(meas, polarization_offset=0):
    return process.add_dimensional_coordinates(meas, {'Polarization Angle (deg)':2*meas['Corotation Angle (deg)']+polarization_offset})

def set_coord_corot(meas, polarization_offset=0):
    return process.define_dimensional_coordinates(meas, {'Polarization Angle (deg)':2*meas['Corotation Angle (deg)']+polarization_offset})

def add_time(meas, time_zero=0, factor=1):
    meas['Time Delay (ps)'] = meas['Delay Stage (mm)']*d_mm_to_t_ps*factor - time_zero
    return meas

def add_coord_time(meas, time_zero=0, factor=1):
    return process.add_dimensional_coordinates(meas, {'Time Delay (ps)':meas['Delay Stage (mm)']*d_mm_to_t_ps*factor - time_zero})

def set_coord_time(meas, time_zero=0, factor=1):
    return process.define_dimensional_coordinates(meas, {'Time Delay (ps)':meas['Delay Stage (mm)']*d_mm_to_t_ps*factor - time_zero})

def add_pump_probe_separation_10x(meas, factor=v_V_to_d_um_10x, galvo_var='Galvo (V)'):
    meas['Pump-Probe Separation (um)'] = meas[galvo_var]*factor
    return meas

def add_coord_pump_probe_separation_10x(meas, factor=v_V_to_d_um_10x, galvo_var='Galvo (V)'):
    return process.add_dimensional_coordinates(meas, {'Pump-Probe Separation (um)':meas[galvo_var]*factor})

def set_coord_pump_probe_separation_10x(meas, factor=v_V_to_d_um_10x, galvo_var='Galvo (V)'):
    return process.define_dimensional_coordinates(meas, {'Pump-Probe Separation (um)':meas[galvo_var]*factor})

def add_pump_probe_separation_50x(meas, factor=v_V_to_d_um_50x, galvo_var='Galvo (V)'):
    meas['Pump-Probe Separation (um)'] = meas[galvo_var]*factor
    return meas

def add_coord_pump_probe_separation_50x(meas, factor=v_V_to_d_um_50x, galvo_var='Galvo (V)'):
    return process.add_dimensional_coordinates(meas, {'Pump-Probe Separation (um)':meas[galvo_var]*factor})

def set_coord_pump_probe_separation_50x(meas, factor=v_V_to_d_um_50x, galvo_var='Galvo (V)'):
    return process.define_dimensional_coordinate(meas, {'Pump-Probe Separation (um)':meas[galvo_var]*factor})

###
### Manipulate data
###

def rephase(ds, var, angle):
    r = ds[f'{var} r']
    phi = ds[f'{var} phase']
    rephased = phi - angle
    x = r*np.cos(rephased)
    y = r*np.sin(rephased)
    ds[f'{var} x'] = x
    ds[f'{var} y'] = y
    ds[f'{var} phase'] = rephased
    return ds

def subtract_time0(meas):
    times = meas['Time Delay (ps)'].data
    scan0 = meas.sel({'Time Delay (ps)':slice(times[0], -1)}).mean(dim='Time Delay (ps)')
    return meas-scan0

##
## Fit birefringence
##

def fit_bf(meas, var, p0=None, FourTheta=True, fit_type='sin'):
    return process.add_processed(meas, (experiment_methods.fit_birefringence, ['Polarization Angle (deg)', var, p0, FourTheta, fit_type]))

def fit_bf_nd(meas, var, compute_vars=[], p0=None, FourTheta=True, fit_type='sin'):
    return process.add_processed_nd(meas, (experiment_methods.fit_birefringence, ['Polarization Angle (deg)', var, p0, FourTheta, fit_type]), coord_vars=['Polarization Angle (deg)'], compute_vars=compute_vars)

def rectangle(xmin, xmax, ymin, ymax, color='red', lw=1):
    return Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, facecolor='None', edgecolor=color, linewidth=lw)

fit_bf_nd_corr_therm = lambda meas: process.add_processed_nd(meas, (experiment_methods.fit_birefringence, ['Polarization Angle (deg)', 'Demod 3 x (corr)']), coord_vars=['Polarization Angle (deg)'])
fit_bf_nd_corr_strain = lambda meas: process.add_processed_nd(meas, (experiment_methods.fit_birefringence, ['Polarization Angle (deg)', 'Demod 1 x (corr)']), coord_vars=['Polarization Angle (deg)'])

fit_bf_nd_temp_therm = lambda meas: process.add_processed_nd(meas, (experiment_methods.fit_birefringence, ['Polarization Angle (deg)', 'Demod 3 x (corr) T integrated']), coord_vars=['Polarization Angle (deg)'])
fit_bf_nd_temp_strain = lambda meas: process.add_processed_nd(meas, (experiment_methods.fit_birefringence, ['Polarization Angle (deg)', 'Demod 1 x (corr) T integrated']), coord_vars=['Polarization Angle (deg)'])

##
## Pump-probe polarization grid
##

def fit_pumpprobe_grid_nd(meas, var, compute_vars=[], p0=None, fit_type='sin', n_fit=181, tie=None, fix=None):
    return process.add_processed_nd(meas, (experiment_methods.fit_pumpprobe_grid, ['Probe Polarization Angle (deg)', 'Pump Polarization Angle (deg)', var, p0, fit_type, n_fit, tie, fix]), coord_vars=['Probe Polarization Angle (deg)', 'Pump Polarization Angle (deg)'], compute_vars=compute_vars)

###
### FFT
###

def add_fft(meas, var, subtract_offset=True):
    meas = meas.copy()
    if subtract_offset:
        meas[var] = meas[var] - meas[var].mean('Time Delay (ps)')
    return process.add_processed_nd(meas, (experiment_methods.meas_fft, ['Time Delay (ps)', var, 0]))

def add_fft_nd(meas, var, coord_vars=['Time Delay (ps)'], compute_vars=[], subtract_offset=True):
    if subtract_offset:
        meas[var] = meas[var] - meas[var].mean('Time Delay (ps)')
    return process.add_processed_nd(meas, (experiment_methods.meas_fft, ['Time Delay (ps)', var, 0]), coord_vars, compute_vars)

###
### Exponential decay
###

def fit_ndecays(meas, y_var, n, p0=None, bounds=None, kwargs_dict={}, x_var='Time Delay (ps)'):
    meas = meas.copy()
    return process.add_processed(meas, (experiment_methods.fit_ndecays_meas, [x_var, y_var, n, p0, bounds, kwargs_dict]))

def fit_ndecays_nd(meas, y_var, n, p0=None, bounds=None, kwargs_dict={}, x_var='Time Delay (ps)', compute_vars=[]):
    meas = meas.copy()
    return process.add_processed_nd(meas, (experiment_methods.fit_ndecays_meas, [x_var, y_var, n, p0, bounds, kwargs_dict]), [x_var], compute_vars)

###
### Plotting
###

def plot_cmap_hist(da, cmap, vlims, ax, n_bins=60, xlabel=None, ylabel='Pixel counts'):
    '''
    plot histogram with given cmap

    args:
        - da: DataArray of variable to plot
        - cmap: cmap to use
        - vlims: (vmin, vmax)
        - n_bins
        - ax: axis to plot on

    '''
    if xlabel==None:
        xlabel=da.name
    bin_edges = np.linspace(vlims[0], vlims[1], n_bins + 1)
    hist, edges = np.histogram(da.values, bins=bin_edges)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    cfunc, sm = helper.colormap_generator(vlims[0], vlims[1], cmap=cmap, cmap_frac=0)
    for jj in range(len(hist)):
        ax.bar(bin_centers[jj], hist[jj], width=bin_edges[jj+1] - bin_edges[jj], align='center', color=cfunc(bin_centers[jj]))
    ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(vlims[0], vlims[1]))

###
### Other
###

def power_to_fluence(power, spot_size=5/10000, pulse_freq=300*1000):
    'power in uW'
    power = power/1e6/25
    pulse_period = 1/pulse_freq
    energy = power*pulse_period
    fluence = 1e6*energy/(np.pi*(spot_size/2)**2) # uJ/cm^2
    return fluence

def parse_datetime_to_seconds(dt_str):
    for fmt in ('%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%d %H:%M:%S'):
        try:
            dt = datetime.strptime(dt_str, fmt)
            # If your times are UTC, uncomment the next line:
            # dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    raise ValueError(f"Time data '{dt_str}' does not match expected formats.")

def process_time_scan(meas, compute_vars=['Time Delay (ps)']):
    meas['reflectivity'] = meas['Demod 2 r'].mean('Polarization Angle (deg)')
    meas['Demod 1 x'] = meas['Demod 1 x']/(2*meas['reflectivity'])
    pre_time_0 = fit_bf(meas.sel({'Time Delay (ps)':meas['Time Delay (ps)'].data[0]}), 'Demod 1 x')
    angle0 = pre_time_0['Birefringence Angle (Demod 1 x)'].data
    meas['Polarization Angle (deg)'] = meas['Polarization Angle (deg)'] + angle0 # like subtracting birefringence angle
    meas['Birefringence Angle (t<0)'] = angle0
    meas = fit_bf_nd(meas, 'Demod 1 x', compute_vars=compute_vars)
    for var in ['Birefringence Offset (Demod 1 x)', 'Diagonal Birefringence (Demod 1 x)', 'Off-diagonal Birefringence (Demod 1 x)']:
        meas = add_fft(meas, var)
    return meas

def bin_average(ds, coord, bins):
    ds_binned = ds.groupby_bins(coord, bins=bins).mean()
    midpoints = [interval.mid for interval in ds_binned[f"{coord}_bins"].values]
    return (
        ds_binned
        .assign_coords({f"{coord}_bins": midpoints})
        .rename({f"{coord}_bins": coord})
    )