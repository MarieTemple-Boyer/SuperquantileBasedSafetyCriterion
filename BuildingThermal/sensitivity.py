
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from superquantile import superquantile
import pandas as pd

#FILENAME = 'Data/wclosed.csv'
FILENAME = 'Data/wopen.csv'
# FILENAME = 'Data/wopen_uninsulated.csv'
# FILENAME = 'Data/wclosed_uninsulated.csv'

SAMPLE_SIZE = 2*10**3
ALPHA = 10**(-1)

EXP_MIN = -4
EXP_MAX = -0.5

BETAS = np.logspace(EXP_MIN, EXP_MAX, 100)
THRESHOLD = 30

BETA = 10**(-1)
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

BETA0 = 10**(-2)


sample_huge = np.array(pd.read_csv(FILENAME))[:, 0]

print(f'Max: {np.max(sample_huge)}')

sample = sample_huge[:SAMPLE_SIZE]

estim_sup = superquantile(sample, alpha=1-ALPHA)

def lim_curve(beta):
    return np.sqrt(ALPHA*SAMPLE_SIZE/5/np.log(3/beta))*(THRESHOLD-estim_sup)

def lim_curve_inv(output_range):
    return 3*np.exp(-ALPHA*SAMPLE_SIZE/5 * ((THRESHOLD-estim_sup)/output_range)**2)

val_range = lim_curve(BETAS)

print(f'Minimal beta for labeling as safe: {lim_curve_inv(OUTPUT_RANGE)}')

fig, ax = plt.subplots(figsize=(5.6, 3.5))
fig.subplots_adjust(left=0.13, right=0.995, top=0.995, bottom=0.21)

ax.semilogx(BETAS, val_range, color='gray')
ax.fill_between(BETAS, val_range, 0, color='blue', alpha=0.4)
ax.fill_between(BETAS, val_range, 30, color='red', alpha=0.4)

ax.grid()
ax.annotate('Labeled as safe', [BETA0, 10.6],
            va='center', ha='center')

ax.annotate('Not labeled as safe', [BETA0, 22],
            va='center', ha='center')

ax.set_xlabel(r'$\beta$')
ax.set_ylabel(r'$y_{\text{max}}-y_{\text{min}}$')

ax.set_xlim(left=10**EXP_MIN, right=10**EXP_MAX)
ax.set_ylim(top=26, bottom=9)

ax.plot([BETA], [OUTPUT_RANGE], marker='o', color='black')
#ax.plot([BETA], [lim_curve(BETA)], marker='D', color='black')
ax.plot([BETA, BETA], [OUTPUT_RANGE, lim_curve(BETA)],
        linestyle='dashed', color='black')

ax.plot([BETA, lim_curve_inv(OUTPUT_RANGE)], [OUTPUT_RANGE, OUTPUT_RANGE],
         linestyle='dotted', color='black')

plt.show()
