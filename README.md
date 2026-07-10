`orenstein-analysis` is a functional python package for loading, processing, and manipulating hierarchical and multidimensional datasets in Joe Orenstein's optics laboratory at UC Berkeley. The best way to think about this packages is as a set of general tools to streamline scripting of new data pipelines and recycle code common to all analysis - most of the heavy lifting comes from xarray and the user can focus on writing only code that is specific to their experiment. See below for a quick example.

The package builds on top of the xarray DataArray and Dataset data structures - for a good introduction to xarray see the [xarray Getting Started and User Guide](https://docs.xarray.dev/en/stable/getting-started-guide/index.html).

Briefly, xarray DataArrays are labeled, indexed wrappers around numpy ndarrays. In addition, there is a high-level distinction between data variables (ndarrays of dependent variables, for example temperature as function of x, y, and z), coordinate variables (ndarrays for independent variables, such as the x, y and z vectors), and dimensions (labels for each axis associated with a data or coordinate variable, such as 'x', 'y', and 'z'). Once data has been put into a Dataset, which is essentially a dictionary of DataArrays, working with the data is highly intuitive and simple. The choice to work with xarray is based on the following:

1. highly functional - for example, storing multidimensional datasets into one data structure reduces the task of processing and isolating desired sections of the data to a few lines of easy-to-read code, coordinates and dimensions are implicitly carried through operations which significantly simplifies code and makes it more readable.
2. general - xarray handles common low-level manipulation of arbitrary datasets so that users can focus on the specifics that differ from dataset to dataset.
3.  extendable - easy to adopt new measurement modalities and datasets without having to rewrite or copy-paste

Familiarity with xarray is important for using this package, however the most important syntactic aspect of xarray for this README is the form in which data and coordinate variables are specified. In particulary, to generate a new data variable to an existing Dataset `ds`, one must add the dictionary element `{'var_name':(dims, data)}` where `var_name` is a label, `data` is a numpy ndarray, and `dims` is a tuple of labels matching each axis of `data`. The same holds for a coordinate variable, except when generating a dimensional coordinate (e.g. the time axis in a timeseries dataset), the dimension is taken as the coordinate label implicitly: `{'coord_name':data}`.

### Setup

To setup this package, firts make a GitHub account if you don't have one already and follow [this how-to](https://docs.github.com/en/authentication/connecting-to-github-with-ssh) to get setup with an SSH key. Then:

1. install git. For homebrew users, run on command line: `brew install git`
2. clone this repository. On the command line run: `git clone git@github.com:alexliebmanp/orenstein-analysis.git`
3. add package path to PYTHONPATH variable of whatever terminal emulator or python IDE that you use. For example, follow [this](https://stackoverflow.com/questions/3402168/permanently-add-a-directory-to-pythonpath).
4. install python packages: xarray, pandas, numpy, matplotlib

Now you can easily import anything in the pacakge, e.g. `import orenstein_analysis`!

### Data organization

Although today there are many powerful databases for storing and organizing data (such as HDF5 or netCDF, which xarray is based on), for the sake of backward compatibility with existing methods of storing data, `orenstein-analysis` assumes the following structure for loading data.

There are two ways of organizing multidimensional data in the Orenstein Lab.

1. A set of data files, each with 1D data

For example, in a pump-probe measurement we measure some signal (and other observables or diagnostics) as a function of time-delay, which gets stored as a text file of the form:

```
[METADATA]
...
...
[DATA]
time delay (ps) signal 1 (V) signal 2  (V)
... ... ...
... ... ...
```

Then, a pump-probe experiment as a function of temperature might look like:

```
data_directory/
  pumpprobe_10K_100mW.dat
  pumpprobe_20K_100mW.dat
  pumpprobe_30K_100mW.dat
```

As explained below, we use `loader.load_ndim_measurement()` to search through the directory and assemble a multidimensional dataset.

2. As a single file, ie a flattened multidimensional dataset.

Here, the data file for the above example would look like

```
data.dat
[METADATA]
...
...
[DATA]
time delay (ps) temperature (K) signal 1 (V) signal 2  (V)
0  10  ...
1  10  ...
2  10  ...
... ... ...
0  20  ...
1  20  ...
2  20  ...
... ... ...
0  30  ...
1  30  ...
2  30  ...
... ... ...
```

As explained below, we use the `loader.load_measurement()` to load in the data as a 1D dataset and then `process.reshape()` to reshape the the dataset from 1D to ND.

For the example above, once the dataset has been turned into an 2D dataset by either method, the user will have access to a data set 'signal 1 (V)' which is a function of 'time delay (ps)' and 'temperature (K)' (for exmample). It is emphasized that adding additional coordinates is trivial within this framework.

### Workflow

The intended workflow for `orenstein-analysis` is diagramed below for the two different data organization schemes

1. Directory source

```mermaid
flowchart LR
  A["\data_directory"\npumpprobe_10K_100mW.dat\npumpprobe_20K_100mW.dat\npumpprobe_30K_100mW.dat] --> B[loader.load_ndim_measurement] --> C[Dataset ds\n1D data processed] --> D[process.add_processed] --> E[ds\n additional processing on top \n now in form to easily visualize or manipulate];
  F[instruction_set] --> B; G[User functions] --> D;
  H[User functions] --> |process.add_processed| F;
 ```

2. Single file source

```mermaid
flowchart LR
  A["data.dat"] --> B[loader.load_measurement] --> C[Dataset ds_1d\n1D data processed] --> D[process.reshape] --> E[Dataset ds\nND data] --> F[process.add_processed_nd] --> G[ds\n additional processing of ND data];
H[instruction_set] --> B;
I[User functions] --> |process.add_processed|H;
J[User functions] --> F;
```

### Instruction sets

The main feature of `loader.load_measurement()` and `loader.load_ndim_measurement()` is the `instruction_set` kwarg, which accepts a list of functions `[f1, f2, f3, ...]`. These are functions, typically defined within an analysis notebook, which accept an xarray Dataset as the only argument and return a modified Dataset. Both loading functions sequentially process each 1-dimensional Dataset after importing, such that if `ds` is the initial dataset, at the end of the loading operation the stored dataset is `f3(f2(f1(ds)))`.

As the example below illustrates, there are several types of functions that can be put into the `instruction_set`, however the function `process.add_processed()` is a useful utility that can be used to easily build such functions, among other things. It takes a measurement and a list of tuples of the form `(function, arguments)` and returns a modified Dataset with new data and coordinate variables according the output of the functions, where each function is passed the measurement and the arguments, `function(measurement, arguments)`. Thus, each function passed to `process.data_processed()` must take a measurement as the first argument and returns `data_vars` and `coord_vars`, which are dictionaries for variables as specified in the xarray documentation (for example, `data_var = {'new_var1':(dims, data)}`).

In addition, the `process.add_processed()` function can be used to incoporate more elaborate processing on multidimensaional data, such as taking a 2D Fourier transforms on already processed data and adding the FT as well as the wave-vector coordinates to the Dataset.

`process.add_processed_nd()` is a generalization of the 1D version.

These functions form the core of this package and with just these functions the main power of the package can be exploited.

### Example

The following is an example of a birefringence experiment the measures a balanced photodiode as a function of the co-rotation of two half-wave-plates and space (x and y). This example can be run in the tests directory of this package. We present the workflow assuming for the two data organization cases:

1. Directory source
```
import os
from orenstein_analysis.measurement import loader
from orenstein_analysis.measurement import process
from orenstein_analysis.experiment import experiment_methods
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# specify path to directory containing datafiles (and only datafiles)
path = os.path.dirname(os.path.realpath(__file__))+'/test_data/'

# define functions for processing, which accept a measurement and return a measurement. These functions wrap more elaborate functions which forms the backbone of the user input. It is in writing these functions that the user tailors to their application.
set_coord = lambda meas: process.define_dimensional_coordinates(meas, {'Polarization Angle (deg)':2*meas['Angle 1 (deg)']})

fit_bf = lambda meas: process.add_processed(meas, (experiment_methods.fit_birefringence, ['Polarization Angle (deg)', 'Demod x']))

# load and preliminary processing of data. Note the only other user input is in defining the new coordinates and python regex strings for extracting coordinate values from filename.
ndim_meas = loader.load_ndim_measurement(path, {'x ($\mu$m)':'_x[0-9]+', 'y ($\mu$m)':'_y[0-9]+'}, instruction_set=[set_coord, fit_bf])
print(ndim_meas)

# visualize data
fig, [ax1, ax2, ax3]  = plt.subplots(1,3)

ndim_meas['Demod x (fit)'].sel({'x ($\mu$m)':2800, 'y ($\mu$m)':2475}, method='nearest').plot(ax=ax1, label='fit')
ndim_meas['Demod x'].sel({'x ($\mu$m)':2800, 'y ($\mu$m)':2475}, method='nearest').plot(ax=ax1, marker='o', ms=8, linestyle='None', label='data')
ax1.legend()
ax1.set_title('Birefringence fit at x = 2800 and y = 2475')

ndim_meas['Birefringence Angle'].plot(ax=ax2, cmap='twilight')
ax2.set_title(r'EuIn$_2$As$_2$')

xr.plot.hist(ndim_meas['Birefringence Angle'], ax=ax3)

fig.set_size_inches(12, 4, forward=True)
plt.tight_layout()
plt.show()
```

2. Single file source
```
import os
from orenstein_analysis.measurement import loader
from orenstein_analysis.measurement import process
from orenstein_analysis.experiment import experiment_methods
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# specify path to file containing dataset
filename = os.path.dirname(os.path.realpath(__file__))+'/test_data/data.dat'

# define functions for processing, which accept a measurement and return a measurement. These functions wrap more elaborate functions which forms the backbone of the user input. It is in writing these functions that the user tailors to their application.
set_coord = lambda meas: process.define_dimensional_coordinates(meas, {'Polarization Angle (deg)':2*meas['Angle 1 (deg)']})

compute_vars = ['x (um)', 'y (um)'] # variables over which we want to compute the birefringence
fit_bf_nd = lambda meas: process.add_processed_nd(meas, (experiment_methods.fit_birefringence, ['Polarization Angle (deg)', 'Demod x']), compute_vars=compute_vars)

# load and preliminary processing of data. Note the only other user input is in defining the new coordinates and python regex strings for extracting coordinate values from filename.
onedim_meas = loader.load_measurement(filename, instruction_set=[set_coord])
ndim_meas = process.reshape(onedim_meas, ['Polarization Angle (deg), 'x (um)', y (um)'])
print(ndim_meas)

# visualize data
fig, [ax1, ax2, ax3]  = plt.subplots(1,3)

ndim_meas['Demod x (fit)'].sel({'x ($\mu$m)':2800, 'y ($\mu$m)':2475}, method='nearest').plot(ax=ax1, label='fit')
ndim_meas['Demod x'].sel({'x ($\mu$m)':2800, 'y ($\mu$m)':2475}, method='nearest').plot(ax=ax1, marker='o', ms=8, linestyle='None', label='data')
ax1.legend()
ax1.set_title('Birefringence fit at x = 2800 and y = 2475')

ndim_meas['Birefringence Angle'].plot(ax=ax2, cmap='twilight')
ax2.set_title(r'EuIn$_2$As$_2$')

xr.plot.hist(ndim_meas['Birefringence Angle'], ax=ax3)

fig.set_size_inches(12, 4, forward=True)
plt.tight_layout()
plt.show()
```

![output from above code!](./tests/output.png)

What this should convey is that once data has been loaded, visualizing and extracting various components is *very* simple and convenient. As a result, users can focus on writing project specific code only.

For the above example, the user defined functions that make it run are relatively short and specific. The only requirements imposed by this package are the format of the inputs and outputs:

```
import numpy as np
import pandas as pd
import xarray as xr
import scipy.optimize as opt
import matplotlib.pyplot as plt

def fit_birefringence(measurement, x_var, y_var, p0=None):
    '''
    fits a corotation scan to 2theta and 4theta components.

    y(x) = a1*sin(2*x + phi1) + a2*sin(4*x + phi2) + b

    args:
        - measurement(Dataset):
        - x(string):
        - y(string):

    returns:
        - data_vars:                dict of tuples (None, val) where the name is a fit parameter and val the corresponding value.
        - coord_vars:               set to None.

    *kwargs:
        - p0:                       list of arguments
    '''
    x = measurement[x_var].data
    y = measurement[y_var].data
    f = lambda var, a2, phi2, a1, phi1, b: a1*np.sin(2*(var+phi1)/180*np.pi) + a2*np.sin(4*(var+phi2)/180*np.pi) + b
    if p0==None:
        a10 = (1/2)*np.max(y)
        a20 = (1/2)*np.max(y)
        phi10 = 0
        phi20 = 0
        b = (1/2)*np.max(y)
        p0 = [a20, phi20, a10, phi10, b]
    popt, pcov = opt.curve_fit(f, x, y, p0=p0)
    xfit = np.linspace(x[0], x[-1],1000)
    yfit = np.asarray([f(i, *popt) for i in xfit])
    popt = redefine_fit_angles(popt)
    names = ['4Theta Amplitude', '4Theta Angle', 'Birefringence Amplitude', 'Birefringence Angle', 'Birefringence Offset']
    data_vars = {}
    coord_vars= {}
    for ii, name in enumerate(names):
        data_vars[name] = ((), popt[ii])
    coord_vars[x_var+' (fit)'] = xfit
    data_vars[y_var+' (fit)'] = ((x_var+' (fit)'), yfit)
    return data_vars, coord_vars


def redefine_fit_angles(params):
    '''
    helper function for fit_birefringence(), which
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
```

### A few final remarks

The syntax for this package needs to be consistent, intuitive, and clear. All data is stored in a xarray Dataset as a DataArray. To distinguish from the xarray syntax so as to avoid confusion between code native to xarray and code native to this package, we will often refer to a Dataset as a measurement. Sometimes, however, the two terms are used interchangeably. If needed, DataArrays will be referred to as measurement_data

The package is divided into two module categories. (1) measurement methods, which are general purpose and do not reference any specific type of experiment, and (2) experimental methods, which is a space to add specific functionality on top of the measurement methods.

For more information on python regular expressions (regexp), which are used with loader.load_ndim_measurement() to extract coordinate values, see [this nice tutorial](https://docs.python.org/3/howto/regex.html#regex-howto).
