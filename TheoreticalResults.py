# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Leon Lettermann

import numpy as np

def decay_eigval_units(params):
    th, h, Om0 = params['OU_k'], params['h'], params['Om0']
    return -((h ** 2 + (Om0 ** 2) * th + th ** 3 -((Om0 ** 3) * (np.sqrt((Om0 ** -6) * (-(h ** 4) + (th ** 2) * ((Om0 ** 2 + th ** 2) ** 2)))))) / (Om0 ** 2 + th ** 2))

def omega_decay(params, t):
    Om0 = params['Om0']
    eigval = decay_eigval_units(params)
    return Om0*np.exp(eigval * t)

def n1_decay(params, t):
    Om0 = params['Om0']
    eigval = decay_eigval_units(params)
    return np.exp(eigval * t)

def z_mean(params, t):
    lam = decay_eigval_units(params)
    alpha, Om0 = params['alpha'], params['Om0']
    return np.cos(alpha)/lam * (np.exp(lam * t) - 1)


def mean(params, t):
    lam = decay_eigval_units(params)
    Om0, alpha = params['Om0'], params['alpha']
    z = np.cos(alpha)/lam * (np.exp(lam*t)-1)
    x = np.sin(alpha)*(-2 * lam + (np.exp(2 * lam * t)) * (2 * lam * np.cos(Om0 * t) + Om0 * np.sin(Om0 * t))) / (4 * (lam ** 2) + Om0 ** 2)
    y = np.sin(alpha)*(Om0 + (np.exp(2 * lam * t)) * (-(Om0 * np.cos(Om0 * t)) + 2 * lam * np.sin(Om0 * t))) / (4 * (lam ** 2) + Om0 ** 2)
    return np.array([x,y,z]).T

def MSD(params, t):
    lam = decay_eigval_units(params)
    alpha, Om0 = params['alpha'], params['Om0']
    return 2 * (lam ** -2) * (-1 + np.exp(lam * t) -(lam * t)) * (np.cos(alpha) ** 2) + 2 * ((4 * (lam ** 2) + Om0 ** 2) ** -2) * (np.sin(alpha) ** 2) * (-4 * (lam ** 2) + Om0 ** 2 -8 * (lam ** 3) * t -2 * lam * (Om0 ** 2) * t + (np.exp(2 * lam * t)) * (4 * (lam ** 2) -(Om0 ** 2)) * np.cos(Om0 * t) + 4 * (np.exp(2 * lam * t)) * lam * Om0 * np.sin(Om0 * t))

def MSD_large_t(params):
    lam = decay_eigval_units(params)
    alpha, Om0 = params['alpha'], params['Om0']
    return -lam/3*((np.cos(alpha)**2)/(lam**2) + 2*(np.sin(alpha)**2)/(4*lam**2 + Om0**2))

def h_critical(th, Om0):
    return np.sqrt(th*(Om0**2 + th**2))