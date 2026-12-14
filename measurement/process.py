'''
process.py

    General methods for processing data.

    TODO: make function(s) for stepping through a multidimensional array and carring out some operation or set of operations.

'''
import numpy as np
import pandas as pd
import xarray as xr
import itertools as iter
import matplotlib.pyplot as plt
import traceback
from scipy.interpolate import RegularGridInterpolator

def add_data_to_measurement(measurement, data_vars={}, coord_vars={}, attrs={}):
    '''
    This function handles one of the most basic operations you can do to a measurement: add a layer of data variables and coordinate variables to the dataset. This is essentially a wrapper around the expressions:

                        measurement[name] = (dims, data)

    Note that this differs in functionality from add_dimensional_coordinates() in that it does not modify any existing data or coordinate variables.

    args:
        - measurement(Dataset):

    returns:
        - modified_measurement(Dataset)

    **kwargs:
        - data_vars:                dictionary where keys are variable names and values are tuples of form (dims, data), where dims are tuples and data is a np.array. Alternatively, the value can be a DataArray.
        - coord_vars:               same form as data_vars, but for coordinate variables.
    '''
    modified_measurement = measurement.copy()
    if data_vars == {}:
        pass
    else:
        for name in list(data_vars):
            modified_measurement[name] = data_vars[name]
    if coord_vars == {}:
        pass
    else:
        for name in list(coord_vars):
            modified_measurement.coords[name] = coord_vars[name]
    if attrs == {}:
        pass
    else:
        for name in list(attrs):
            modified_measurement.attrs[name] = attrs[name]
    return modified_measurement

def add_processed(measurement, function_set):
    '''
    Sequentially operate on measurement with function in function_set and add new measurement variables according to the output of each function, which have the form of data_vars and coord_vars dictionaries with keys as names for new variables. The function take measurement as first argument.

    Todo: figure out a good way to handle kwargs.

    args:
        - measurement(Dataset):
        - function_set:              list of tuples (function, arguments). each function must take measurement as first input and return data_vars and coord_vars.

    returns:
        - modified_measurement(Dataset)
    '''
    modified_measurement = measurement.copy()
    if type(function_set) is tuple or hasattr(function_set, '__call__'):
        function_set = [function_set]
    for fs in function_set:
        if hasattr(fs, '__call__'):
            f = fs
            args=None
        else:
            f = fs[0]
            args=fs[1]
        if args==None:
            data_vars, coord_vars, attrs = f(measurement)
        else:
            data_vars, coord_vars, attrs = f(measurement, *args)
        modified_measurement = add_data_to_measurement(modified_measurement, data_vars, coord_vars, attrs)
    return modified_measurement

def add_processed_nd(measurement, function_set, coord_vars=[], compute_vars=[]):
    '''
    General utility for processing data after loading.

    Takes a measurement (Dataset) and for all values in compute_vars, acts the function_set as a function of coord_vars, and adds processed data to Dataset. Coords must be dimensional coordinates! If compute_vars=[], defaults to coord_vars of the dataset not in coord_vars (function input)

    args:
        - measurement(Dataset):
        - function_set:              list of tuples (function, arguments). each function must take measurement as first input and return data_vars and coord_vars.

    returns:
        - modified_measurement(Dataset)
    '''

    if type(function_set) is tuple:
        function_set = [function_set]
    if coord_vars==[]:
        coord_vars = list(measurement.coords)
    if compute_vars==[]:
        compute_vars = list(measurement.coords)
        for coord in coord_vars:
            compute_vars.remove(coord)
    coord_data = []
    measurement_list = []
    for coord in compute_vars:
        d = measurement[coord].data
        if d.shape==():
            compute_vars.remove(coord)
        else:
            coord_data.append(d)
    coord_vals = gen_coordinates_recurse(coord_data, len(coord_data)-1)
    for vals in coord_vals:
            coords_dict = {}
            for ii, coord in enumerate(compute_vars):
                coords_dict[coord] = vals[ii]
            #print(coords_dict)
            sub_measurement = measurement.sel(coords_dict)
            sub_measurement.drop_vars(coord_vars)
            modified_measurement = add_processed(sub_measurement, function_set)
            modified_measurement = add_dimensional_coordinates(modified_measurement, coords_dict)
            measurement_list.append(modified_measurement)
    try:
        return xr.combine_by_coords(measurement_list)
    except Exception:
        traceback.print_exc()
        return measurement_list

def define_dimensional_coordinates(measurement, coordinates):
    '''
    Adds a dimensional coordinate variable to measurement and replaces default dimensions on all data variables in the data to match new dimension. Only intended to work for 1 dimensional Datasets.

    args:
        - measurement(Dataset):     input measurement
        - coordinates:              dictionary of key:value for name and coordinate data

    returns:
        - modified_measurement(Dataset):
    '''
    if len(list(coordinates))>1:
        raise ValueError('ambiguous input. Coordinates dictionary must contain only one new coordinate.')
    coordinate_name = list(coordinates)[0]
    coordinate_data = coordinates[coordinate_name]
    if type(coordinate_data) is xr.core.dataarray.DataArray:
        coordinate_data = coordinate_data.data
    modified_measurement = measurement.copy()
    old_dims = list(modified_measurement.dims)
    rename_dict = {}
    for i in old_dims:
        if 'dim' in i:
            rename_dict[i] = coordinate_name
    modified_measurement = modified_measurement.rename(rename_dict)
    modified_measurement.coords[coordinate_name] = coordinate_data
    return modified_measurement

def add_dimensional_coordinates(measurement, coordinates):
    '''
    Adds dimensional coordinate variables and modifies all data variables to be functions of these new dimension in order as they appear in the dictionary.

    args:
        - measurement(Dataset):     input measurement
        - coordinates:              dictionary of key:value for name and coordinate data

    returns:
        - modified_measurement(Dataset):
    '''
    coordinate_names = list(coordinates)
    modified_measurement = measurement.copy()
    for coord_name in coordinate_names:
        coord_data = coordinates[coord_name]
        if type(coord_data) is xr.core.dataarray.DataArray:
            coord_data = coord_data.data
        modified_measurement.coords[coord_name] = coord_data
    for coord_name in coordinate_names: # [::-1] to reverse order.
        for data_var in list(measurement.data_vars):
            modified_measurement[data_var] = modified_measurement[data_var].expand_dims(dim=coord_name)
    return modified_measurement

def reshape(measurement, coordinates):
    '''
        Takes a measurement with N-dimensional data stored as 1D and reshapes according to coordinates list. That, is for each label in coordinates, it treats that as a dimensional coordinate.

        args:
            - measurement:  1D measurement
            - coordinates:  list of data or coord variables by which to reshape
    '''
    attrs = measurement.attrs
    data_variables = list(measurement.data_vars.keys())+list(measurement.coords.keys())
    for coord in coordinates:
        if coord not in data_variables:
            raise ValueError(f'Invalid coordinate {coord}. Please choose from list {data_variables}')
    coordinates.reverse()
    coords_dict = {}
    coords_dims = []
    coords_vects = []
    for coord in coordinates:
        coord_array = measurement[coord]
        coord_vect = np.unique(coord_array.values)
        coord_dim = len(coord_vect)
        coords_dict[coord] = coord_vect
        coords_dims.append(coord_dim)
        coords_vects.append(coord_vect)
        data_variables.remove(coord)
    reshape_tuple = tuple(coords_dims)

    # prepare the data_vars data bins
    data_vars_data = []
    for data_var in data_variables:
        data = np.zeros(reshape_tuple)
        data_vars_data.append(data)

    # loop through each line of measurement and update data
    num_points = len(measurement[data_variables[0]].data)
    for i in range(num_points):
        indx = []
        for ii, coord in enumerate(coordinates):
            coord_val = measurement[coord].data[i]
            coord_indx = np.where(coords_vects[ii]==coord_val)
            indx.append(coord_indx)
        for jj, data_var in enumerate(data_variables):
            data_val = measurement[data_var].data[i]
            data_vars_data[jj][*indx] = data_val

    # create data_vars dict
    data_vars_dict = {}
    for ii, data_var in enumerate(data_variables):
        data = data_vars_data[ii]
        data_vars_dict[data_var] = (coordinates, data)

    reshaped_measurement = xr.Dataset(data_vars=data_vars_dict, coords=coords_dict, attrs=attrs)

    return reshaped_measurement

def gen_coordinates_recurse(range_list, n, pos_list=[], current_pos=None):
    '''    given an empty pos_list, and a range_list, recursively generates a list of positions that span the spacce in range_list. Note that positions are written from first entry in range_list to last.

    args:
        - range_list:       a list of np arrays, where each array is a range of interest.
        - n:                max index of arrays in range_list, needed for recursion
        - post_list:        should be an empty list which the function will append to
        - current_pos:      n+1 dim array that carries around the positions to append for each recursive iteration.

    returns:
        - post_list
    '''
    if n==len(range_list)-1:
        current_pos = np.asarray([i[0] for i in range_list])#np.asarray(range_list)[:,0]
        pos_list = []
    if n>=0:
        for i in range_list[n]:
            current_pos[n] = i
            pos_list = gen_coordinates_recurse(range_list, n-1, pos_list, current_pos)
    else:
        pos_list.append(np.copy(current_pos))

    return pos_list

def select_around_radius(measurement, target_coordinate, neighbor_range):
    '''
    args:
        - ds: ds to select from
        - target_coordinate: dictionary of key value pairs where keys are data coordinates and values are target coordinate values
        - radius: dictionary, where values are radius in indices to select
    returns:
        - ds_radius: 
    '''

    # Find the nearest indices
    indices = {}
    isel_dict = {}
    for key in list(target_coordinate.keys()):
        nearest_idx = measurement.sel({key:target_coordinate[key]}, method='nearest')[key].values
        idx = np.abs(measurement[key] - nearest_idx).argmin().item()
        indices[key] = idx
        isel_dict[key] = slice(idx - neighbor_range[key], idx + neighbor_range[key]+1)

    # Select neighboring points using .isel (index-based selection)
    selected_data = measurement.isel(isel_dict)
    
    return selected_data

def grid_linecut(ds, start_idx, segments, variables=None):
    """
    Extract a linecut along grid indices from an xarray Dataset.
    
    Parameters
    ----------
    ds : xr.Dataset
        Input Dataset with 2D spatial data indexed by 'x (um)' and 'y (um)'.
    start_idx : tuple of int
        (x_index, y_index) starting point in index space.
    segments : list of tuples
        Each segment is (dx, dy, n_points) where dx and dy are the per-step
        index increments and n_points is the number of steps.
        e.g. [(1, -1, 20), (0, 1, 20), (-1, 0, 20)] for a 3-segment path.
    variables : list of str, optional
        Variable names to extract. If None, extracts all data variables.
    
    Returns
    -------
    xr.Dataset
        Dataset with extracted values along the path, indexed by 'distance'.
        Includes 'x' and 'y' coordinates of the path points.
    """
    if variables is None:
        variables = list(ds.data_vars)
    
    xs = ds['x (um)'].values
    ys = ds['y (um)'].values
    
    # Build index path from segments
    x_idx, y_idx = start_idx
    x_indices = []
    y_indices = []
    
    for dx, dy, n_points in segments:
        for i in range(n_points):
            x_indices.append(x_idx)
            y_indices.append(y_idx)
            x_idx += dx
            y_idx += dy
    
    x_indices = np.array(x_indices)
    y_indices = np.array(y_indices)
    
    # Physical coordinates along the path
    path_x = xs[x_indices]
    path_y = ys[y_indices]
    
    # Cumulative distance along the path
    dx = np.diff(path_x, prepend=path_x[0])
    dy = np.diff(path_y, prepend=path_y[0])
    distance = np.cumsum(np.sqrt(dx**2 + dy**2))
    
    # Extract values for each variable
    result = xr.Dataset(coords={'distance': distance})
    result['x'] = ('distance', path_x)
    result['y'] = ('distance', path_y)
    
    for var in variables:
        data = ds[var].values
        result[var] = ('distance', data[y_indices, x_indices])
    
    result.attrs['start_idx'] = start_idx
    result.attrs['segments'] = segments
    
    return result

def linecut(da, linecut_dict, n_points=200):
    """
    Extract a linecut from an xarray DataArray along an arbitrary line.
    
    Parameters
    ----------
    da : xr.DataArray
        Input DataArray with N-dimensional data
    linecut_dict : dict
        Dictionary defining the line endpoints for each dimension to cut along,
        e.g. {'x': (0, 100), 'y': (50, 200), 'z': (0, 10)}
        Can specify 1 to N dimensions.
    n_points : int
        Number of points to sample along the linecut
    
    Returns
    -------
    xr.DataArray
        DataArray with values interpolated along the linecut,
        indexed by 'distance' coordinate
    """
    
    cut_dims = list(linecut_dict.keys())
    
    for dim in cut_dims:
        if dim not in da.dims:
            raise ValueError(f"Dimension '{dim}' not found in DataArray")
    
    # Create coordinate arrays along the line
    cut_coords = {}
    for dim in cut_dims:
        start, end = linecut_dict[dim]
        cut_coords[dim] = np.linspace(start, end, n_points)
    
    # Calculate distance along the line
    distance_sq = sum((cut_coords[dim] - linecut_dict[dim][0])**2 for dim in cut_dims)
    distance = np.sqrt(distance_sq)
    
    # Identify non-cut dimensions
    other_dims = [dim for dim in da.dims if dim not in cut_dims]
    
    # Order cut_dims according to their order in da.dims
    cut_dims_ordered = [dim for dim in da.dims if dim in cut_dims]
    
    if other_dims:
        # Move cut dimensions to the end in their original order
        reordered = da.transpose(*other_dims, *cut_dims_ordered)
        other_shape = [reordered.sizes[dim] for dim in other_dims]
        result_shape = other_shape + [n_points]
        result = np.empty(result_shape)
        
        # Build interpolator coords in correct order
        interp_coords = tuple(da.coords[dim].values for dim in cut_dims_ordered)
        
        # Iterate over all combinations of non-cut dimensions
        for idx in np.ndindex(*other_shape):
            data_slice = reordered.values[idx]
            interpolator = RegularGridInterpolator(
                interp_coords, data_slice, method='linear',
                bounds_error=False, fill_value=np.nan
            )
            points = np.column_stack([cut_coords[dim] for dim in cut_dims_ordered])
            result[idx] = interpolator(points)
        
        # Build output DataArray
        coords_out = {dim: da.coords[dim] for dim in other_dims}
        coords_out['distance'] = distance
        
        result_da = xr.DataArray(
            result, 
            dims=other_dims + ['distance'],
            coords=coords_out,
            name=da.name
        )
    else:
        # All dimensions are being cut
        interp_coords = tuple(da.coords[dim].values for dim in cut_dims_ordered)
        
        # Transpose data to match cut_dims_ordered
        reordered = da.transpose(*cut_dims_ordered)
        
        interpolator = RegularGridInterpolator(
            interp_coords, reordered.values, method='linear',
            bounds_error=False, fill_value=np.nan
        )
        points = np.column_stack([cut_coords[dim] for dim in cut_dims_ordered])
        result = interpolator(points)
        
        coords_out = {'distance': distance}
        
        result_da = xr.DataArray(result, dims=['distance'], coords=coords_out, name=da.name)
    
    result_da.attrs = da.attrs.copy()
    result_da.attrs['linecut'] = linecut_dict
    
    return result_da