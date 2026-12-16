""" Performance. """

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from superquantile import superquantile
import pandas as pd

#FILENAME = 'Data/wclosed.csv'
FILENAME = 'Data/wopen.csv'


SAMPLE_SIZE = 2*10**3
ALPHA = 10**(-1)
BETA = 10**(-1)

N_ESTIM_P = 10**3

OUTPUT_MIN = 18
OUTPUT_MAX = 37
OUTPUT_RANGE = OUTPUT_MAX - OUTPUT_MIN

N_VALS = 10**3

''' Graphical parameters '''
font = {'size': 15}
# font = {'size': 15}
matplotlib.rc('font', **font)
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'

ORD_MAX = 1.2
ORD_MIN = -0.02
ABS_MIN = 23
ABS_MAX = 32

ORD_ARROW = 0.7

sample_huge = np.array(pd.read_csv(FILENAME))[:,0]

sample = sample_huge[:SAMPLE_SIZE]



eta_bar = OUTPUT_RANGE * \
    np.sqrt((5 * np.log(3/BETA)) / (ALPHA*SAMPLE_SIZE))

estim_sup = superquantile(sample, alpha=1-ALPHA)


def upper_brown(threshold, sup, eta, alpha, sample_size):
    ''' Return an upper bound of the probability of labeling as safe. '''
    gap = threshold-sup-eta
    res = 3*np.exp(-alpha * gap**2 * sample_size /
                   (5*OUTPUT_RANGE**2)) * (gap < 0) + (gap >= 0)
    return 1-(1-res)*(res <= 1)


def lower_brown(threshold, sup, eta, alpha, sample_size):
    ''' Return a lower bound of the probability of labeling as safe. '''
    gap = threshold-sup-eta
    return (1-np.exp(-2 * alpha**2 * gap**2 * sample_size / OUTPUT_RANGE**2)) \
        * (gap >= 0)


def lower_wang(threshold, sup, eta, alpha, sample_size):
    ''' Return a lower bound of the probability of labeling as safe. '''
    gap = threshold-sup-eta
    res = (1-3*np.exp(-1/11 * alpha * gap**2 * sample_size \
                            / OUTPUT_RANGE**2)) \
                * (gap >= 0)
    return res * (res >= 0)



thresholds = np.linspace(max(OUTPUT_MIN, ABS_MIN),
                         min(OUTPUT_MAX, ABS_MAX),
                         N_VALS)

prob_max = upper_brown(thresholds, estim_sup, eta_bar, ALPHA, SAMPLE_SIZE)

low_brown = lower_brown(thresholds, estim_sup, eta_bar, ALPHA, SAMPLE_SIZE)
low_wang = lower_wang(thresholds, estim_sup, eta_bar, ALPHA, SAMPLE_SIZE)

prob_min = np.zeros((2, N_VALS))
prob_min[0, :] = low_brown
prob_min[1, :] = low_wang
prob_min = np.max(prob_min, axis=0)


# Approximation using bootstrap
tab_estim_sup_bootstrap = np.zeros(N_ESTIM_P)
for i in range(N_ESTIM_P):
    sample_bootstrap = np.random.choice(sample, size=SAMPLE_SIZE, replace=True)
    tab_estim_sup_bootstrap[i] = superquantile(sample_bootstrap, alpha=1-ALPHA)
estim_prob_rej = np.sum(tab_estim_sup_bootstrap[:, np.newaxis]+eta_bar\
                                < thresholds,
                        axis=0)/N_ESTIM_P



fig, ax = plt.subplots(figsize=(5.6, 3.4))
fig.subplots_adjust(left=0.2, right=0.88, top=0.9, bottom=0.2)

ax.set_xlim(left=15, right=40)

ax.fill_between(thresholds,
                prob_min,
                prob_max,
                color='gray',
                alpha=0.2,
                label=r'Area for $\mathbb{P}(W_n)$')


ax.set_ylim(bottom=ORD_MIN, top=ORD_MAX)

# Superquantile
ax.plot([estim_sup, estim_sup],
        [0,1],
        color='blue')
ax.annotate(r'$\widehat{\overline{q}}_{1-\alpha, n}$',
            [estim_sup, 1],
            ha='center', va='bottom', color='blue')
# arrow
ax.annotate('', xy=(estim_sup, ORD_ARROW),
            xytext=(estim_sup+eta_bar, ORD_ARROW),
            arrowprops={'arrowstyle': '<->', 'color': 'black'})
ax.annotate(r'$\overline{\eta}$', xy=(estim_sup+eta_bar/2, ORD_ARROW),
            color='black', ha='center', va='bottom')


# Probability of rejecting
ax.plot(thresholds,
        estim_prob_rej,
        color='red',
        label=r'$\mathbb{P}(W_n)$ (bootstrap)')

ax.grid()
#ax.legend()

ax.set_xlabel(r'Threshold ($s$)')
ax.set_ylabel(r'Probability of rejecting $H_0$'+ '\n(bootstrap)')

ax.legend(loc='lower right')

ax.set_xlim(left=ABS_MIN, right=ABS_MAX)
plt.show()
