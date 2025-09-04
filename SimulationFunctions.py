# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Leon Lettermann

import numpy as np
import matplotlib.pyplot as plt
import jax
jax.config.update('jax_platform_name', 'cpu')
import jax.numpy as jnp
import jax.random as jr
import diffrax


def eom(t, x, params):
    """The Equation of motion for the system
    
    Args:
    t: float, time
    x: array, state vector [Omega, n1, n2, r]
    params: dict, parameters of the system, keys: OU_k, alpha, Om0, h
    """
    OU_k, alpha, Om0 = params['OU_k'], params['alpha'], params['Om0']
    Om = x[0]
    n1 = x[1]
    n2 = x[2]
    r = x[3]
    dOm = - OU_k * (Om - Om0*n1)
    dn1 = jnp.cross(Om, n1)
    dn2 = jnp.cross(Om, n2)
    dr = jnp.cos(alpha) * n1 + jnp.sin(alpha) * n2
    return jnp.array([dOm, dn1, dn2, dr])


# Vectorize the EOM
eom_v = jax.vmap(eom, in_axes=(None,0,None), out_axes=0)

# Noise amplitude matrices:
def noise_amps(t, y, args):
    """The noise amplitudes for the system, in the form of a 4x3x3 matrix, where the first index is the four 
    different state vectors, the second index is the three different components of these vectors sources, 
    and the third index is the three different independent components of the noise"""
    amps = jnp.stack([jnp.stack((np.array([args['h'],0,0]), np.zeros(3), np.zeros(3), np.zeros(3)), axis=0),
                      jnp.stack((np.array([0,args['h'],0]), np.zeros(3), np.zeros(3), np.zeros(3)), axis=0),
                      jnp.stack((np.array([0,0,args['h']]), np.zeros(3), np.zeros(3), np.zeros(3)), axis=0)], axis=-1)
    return amps
noise_amps_v = jax.vmap(lambda t,y,args: noise_amps(t,y,args), in_axes=(None,0,None), out_axes=0)

def noise_amps_multimatrix(t, y, args):
    """The noise amplitudes for the multiple systems, 
    Mapping the different simulations to different noise sources for independent runs"""
    n = y.shape[0]
    eye = np.eye(n).reshape(n, 1, 1, n, 1)
    noise_amp_matrix = noise_amps_v(t, y, args)
    return noise_amp_matrix[:,:,:,None,:] * eye
#noise_amps_v = jax.vmap(lambda t,y,args: noise_amps(t,y,args), in_axes=(None,0,None), out_axes=2)

def build_eom_term(key, ts, NSims):
    """Build the terms for the ODE solver
    
    Args:
    key: PRNGKey, random key for the noise process
    ts: array, time points
    NSims: int, number of simulations
    """
    eom_term = diffrax.ODETerm(eom_v)
    noise_process = diffrax.VirtualBrownianTree(ts[0], ts[-1], tol=1e-3, shape=(NSims,3), key=key)
    noiseterm = diffrax.ControlTerm(noise_amps_multimatrix, noise_process)
    terms = diffrax.MultiTerm(eom_term, noiseterm)
    return terms

def run_sims(params, ts, NSims=1, NCores=1, ini_key = 0):
    """Run the simulations
    
    Args:
    params: dict, parameters of the system, keys: OU_k, alpha, Om0, h
    ts: array, time points
    NSims: int, number of simulations per core
    NCores: int, number of cores to use
    """
    x0 = np.array([[0.,0,params['Om0']], [0,0,1],[1,0,0],[0,0,0]]) # Omega, n1, n2, r
    x0_v = jnp.tile(x0, (NSims,1,1))
    saveat = diffrax.SaveAt(ts=ts)
    
    solver = diffrax.Ralston()

    def runsim(key):
        return diffrax.diffeqsolve(build_eom_term(key, ts, NSims), solver, t0=ts[0], t1=ts[-1], dt0=1e-2, y0=x0_v, saveat=saveat, max_steps=5000000, args=params)
    solfull = jax.pmap(runsim)(jr.split(jr.PRNGKey(ini_key), NCores))
    sol = solfull.ys
    sol = jnp.concatenate([s for s in sol], axis=1)
    return sol
