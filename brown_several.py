""" Critère de décision avec le superquantile en utilisant les inégalités de Brown """

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

ALPHA = 0.1
BETA = 0.1

THRESHOLD = 30

SAMPLE_SIZES_EXP = [3, 4, 5]
SAMPLE_SIZES_FACT = [2, 2, 2]
SAMPLE_SIZES = [SAMPLE_SIZES_FACT[i]*10**SAMPLE_SIZES_EXP[i] for i in range(len(SAMPLE_SIZES_EXP))]

MIN = 15
MAX = 37


''' Graphical parameters '''
font = {'size': 20}
matplotlib.rc('font', **font)
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'


def inverse_power10(n):
    """ If n=10**a then return a. """
    return int(np.round(np.log(n)/np.log(10)))

def eta_bar(ALPHA, BETA, sample_size, output_range):
    ''' Compute an upper bound of eta_* '''
    return output_range \
        * np.sqrt((5 * np.log(3/BETA)) / (ALPHA*sample_size))


def upper_brown(superquantile, eta, alpha, sample_size, output_range):
    ''' Return an upper bound of the probability of labeling as safe. '''
    gap = THRESHOLD-superquantile-eta
    res = 3*np.exp(-ALPHA * gap**2 * sample_size / 
                   (5*output_range**2)) * (gap < 0) + (gap >= 0)
    return 1-(1-res)*(res <= 1)


def lower_brown(superquantile, eta, alpha, sample_size, output_range):
    ''' Return a lower bound of the probability of labeling as safe. '''
    gap = THRESHOLD-superquantile-eta
    return (1-np.exp(-2 * ALPHA**2 * gap**2 * sample_size / output_range**2)) * (gap >= 0)


def lower_wang(superquantile, eta, alpha, sample_size, output_range):
    gap = THRESHOLD-superquantile-eta
    res = (1-3*np.exp(-1/11 * ALPHA * gap**2 * sample_size / output_range**2)) \
        * (gap >= 0)
    return res * (res >= 0)



cmap = plt.get_cmap('tab10')
linestyles = ['dotted', 'dashed', 'solid', 'dashdot']

N = 10**3

sup_val = np.linspace(MIN, MAX, N)

fig, ax = plt.subplots(figsize=(7.5, 3.7))

fig.subplots_adjust(left=0.13, right=0.995, top=0.995, bottom=0.18)

ax.set_xlim(left=MIN, right=MAX)

for k, sample_size in enumerate(SAMPLE_SIZES):
    eta_bar_const = eta_bar(ALPHA, BETA, sample_size, MAX-MIN)
    low_brown = lower_brown(sup_val, eta_bar_const, ALPHA, sample_size, MAX-MIN)
    low_wang = lower_wang(sup_val, eta_bar_const, ALPHA, sample_size, MAX-MIN)
    prob_min = np.zeros((2, N))
    prob_min[0, :] = low_brown
    prob_min[1, :] = low_wang
    prob_min = np.max(prob_min, axis=0)
    prob_max = upper_brown(sup_val, eta_bar_const, ALPHA, sample_size, MAX-MIN)
    label = fr'${SAMPLE_SIZES_FACT[k]}\times10^{SAMPLE_SIZES_EXP[k]}$'
    ax.plot(sup_val,
            prob_min,
            label=label,
                    color=cmap(k),
                    linestyle = linestyles[k])
    ax.plot(sup_val,
            prob_max,
            color=cmap(k),
            linestyle = linestyles[k])
    ax.fill_between(sup_val,
                    prob_min,
                    prob_max,
                    color=cmap(k),
                    alpha=0.2)
ax.plot([THRESHOLD, THRESHOLD], [0, 1], color='black')
ax.plot([THRESHOLD, MAX], [BETA, BETA], color='black')
ax.plot([MIN, THRESHOLD], [BETA, BETA], color='gray')
            
ax.annotate(r'$s$', xy=(THRESHOLD, 0), ha='center', va='top')
ax.annotate(r'$\beta$', xy=(MIN, BETA), ha='right', va='center', color='gray')

ax.set_ylabel(r'Probability of rejecting $H_0$')
ax.set_xlabel(r'$\overline{q}_{1-\alpha}$')
ax.set_ylim(bottom = -0.1, top = 1.05)

ax.grid()

fig.legend(title='Sample size')



plt.show()
