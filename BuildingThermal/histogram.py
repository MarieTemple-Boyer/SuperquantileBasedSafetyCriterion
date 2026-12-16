""" Plot histogram. """

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from superquantile import superquantile
import pandas as pd

FILENAME = 'Data/wclosed.csv'
#FILENAME = 'Data/wopen.csv'
# FILENAME = 'Data/wopen_uninsulated.csv'
# FILENAME = 'Data/wclosed_uninsulated.csv'

SAMPLE_SIZE = 2*10**3
ALPHA = 10**(-1)

BETA = 10**(-1)

THRESHOLD = 30

OUTPUT_MIN = 18
OUTPUT_MAX = 37
OUTPUT_RANGE = OUTPUT_MAX - OUTPUT_MIN

''' Graphical parameters '''
font = {'size': 20}
# font = {'size': 15}
matplotlib.rc('font', **font)
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
ORD_ARROW = 0.2


sample_huge = np.array(pd.read_csv(FILENAME))[:, 0]

print(f'Max: {np.max(sample_huge)}')


sample = sample_huge[:SAMPLE_SIZE]

eta_bar = OUTPUT_RANGE * np.sqrt((5 * np.log(3/BETA)) / (ALPHA*SAMPLE_SIZE))

estim_sup = superquantile(sample, alpha=1-ALPHA)
ncrit = 5/ALPHA*np.log(3/BETA) * (OUTPUT_RANGE/(THRESHOLD-OUTPUT_MIN))**2

print(f'critical sample size: {ncrit}')
print(f'eta_bar: {eta_bar}')
print(f's-eta_bar: {THRESHOLD-eta_bar}')
print(f'estim sup: {estim_sup}')

fig, ax = plt.subplots(figsize=(5.6, 3.5))
fig.subplots_adjust(left=0.14, right=0.995, top=0.88, bottom=0.18)


NBINS = 30

bins, count, _ = ax.hist(sample, bins=NBINS, density=True, color='grey')
_, xlim_right = ax.get_xlim()
_, ylim_left = ax.set_ylim()
ax.plot([THRESHOLD, THRESHOLD], [0, ylim_left], color='black')

ax.plot([THRESHOLD-eta_bar, THRESHOLD-eta_bar], [0, ylim_left],
        linestyle='dashdot', color='black')
# ax.annotate(r'$s - \overline{\eta}$', [THRESHOLD-eta_bar, 0],
#            va='top', ha='center')


ax.plot([estim_sup, estim_sup], [0, ylim_left], color='blue')

ax.annotate('', xy=(THRESHOLD, ORD_ARROW),
            xytext=(THRESHOLD-eta_bar, ORD_ARROW),
            arrowprops={'arrowstyle': '<->', 'color': 'black'})
ax.annotate(r'$\overline{\eta}$', xy=(THRESHOLD-eta_bar/2, ORD_ARROW),
            ha='center', va='bottom')

ax.set_xlabel(r'$Y$')
ax.set_ylabel('Frequency')

_, ylimtop = ax.get_ylim()

ax.annotate(r's', [THRESHOLD, ylimtop], va='bottom', ha='center')
ax.annotate(r'$\widehat{\overline{q}}_{1-\alpha, n}$', [estim_sup, ylimtop],
            color='blue', va='bottom', ha='center')

ax.grid()
plt.show()
