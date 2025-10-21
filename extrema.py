import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

CURVE_SMOOTHENING = 0.05
X_MIN = 20
X_MAX = 70
#fart
# must have a CSV file in the same directory. first column = x, second column = y
filename = "Neon Data.csv"
data: pd.DataFrame = pd.read_csv(filename)

# set bounds to the data
x_col = data.columns[0]
data = data[(data[x_col] >= X_MIN) & (data[x_col] < X_MAX)]

# for later use (curve fitting), the horizontal data must be in increasing order
data = data.sort_values(by=data.columns[0])

#data.drop_duplicates(subset=data.columns[0], keep='first', inplace=True)
x_raw, y_raw = data.to_numpy().T    # .T = transposed (cols->rows)

# ---------------Create a fit curve--------------

# The curve fitting object only accepts datapoints where there are no x-duplicates.
# There are x-duplicates in the data when the Frank-Hertz machine does multiple loops of voltage,
# each producing a slightly different current. 
# This variation is still important for building the curve, so the duplicate y-values must be collapsed into one
# for each x-value. 
# That is done here with a mean

# Assume dataframe has 2 columns, for x and y
x_col, y_col = data.columns[0], data.columns[1]
data_avg = (
    data.groupby(x_col, as_index=False)[y_col]
    .median()
    )
    # results in one row of x and one y, where y is the mean of previously grouped y's

# unpack into numpy arrays
x_avg, y_avg = data_avg[x_col].to_numpy(), data_avg[y_col].to_numpy()

spline = UnivariateSpline(x_avg, y_avg, k=3, s=CURVE_SMOOTHENING) 
# a Spline is a piecewise function to fit complex patterns such as this 
# oscillating data
# k=3: order of the piecewise polynomial
# 3 is the usual choice because it guarantees continuity to
# the first and second derivative
# s: smoothness of fit

# get the derivative of the spline, which is also a spline
spline1: UnivariateSpline = spline.derivative(n=1)

# sample the derivative on a fine grid
xf = np.linspace(x_avg.min(), x_avg.max(), 10_000)     # create 10,000 points that make up the derivative curve
y1 = spline1(xf)

# find minima and maxima based om sign changes
# minima: negative to positive, maxima: positive to negative
min_intervals = np.where((y1[:-1] < 0) & (y1[1:] > 0))[0]
    # first, find an interval where some number of points to the left are negative
    # and some number of points are positive. 
    # function where(...) returns a tuple. [0] unpacks it into just a list

max_intervals = np.where((y1[:-1] > 0) &  (y1[1:] < 0))[0]

minima_x = xf[min_intervals]
maxima_x = xf[max_intervals]

minima_y = spline(minima_x)
maxima_y = spline(maxima_x)

print('----------------------')
print("found minima at V=\n")
for v in minima_x:
    print(v)
print('----------------------')
print("found maxima at V=\n")
for m in maxima_x:
    print(m)
print('----------------------')



plt.plot(x_raw, y_raw, '.', alpha=0.04, label='raw data')      # '.': point style, alpha: transparency
plt.plot(xf, spline(xf), '-', label='spline fit')
plt.scatter(minima_x, minima_y, marker='v', c='red', label='minima')
plt.scatter(maxima_x, maxima_y, marker='^', c='green', label='maxima')
plt.legend()
plt.show()
