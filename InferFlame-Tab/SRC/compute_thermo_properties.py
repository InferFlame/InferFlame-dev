#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import numpy as np
import cantera as ct
from multiprocessing import Pool

def process_sample(sample_chunk, mech_file, pressure, transport_indices):
    gas = ct.Solution(mech_file)
    Y_all, h = sample_chunk[:, 1:], sample_chunk[:, 0]
    n_samples = len(Y_all)
    results = np.zeros((n_samples, 6 + len(transport_indices)))
    
    for i in range(n_samples):
        gas.HPY = h[i], pressure, Y_all[i]
        T, mu, psi = gas.T, gas.viscosity, gas.density / pressure
        alpha = gas.thermal_conductivity / gas.cp_mass
        mean_molecular_weight= gas.mean_molecular_weight
        cp = gas.cp_mass
        rhoD_species = gas.density * gas.mix_diff_coeffs[transport_indices] if transport_indices.size > 0 else []
        results[i] = [T, mu, psi, alpha, cp, mean_molecular_weight, *rhoD_species]
    
    return results

def compute_thermo(arr, mechanism_file, pressure, transport_species_names, processes=None):
    gas = ct.Solution(mechanism_file)
    transport_indices = np.array([gas.species_index(species) for species in transport_species_names])
    arr_2d = arr.reshape(-1, arr.shape[-1])
    processes = processes or Pool()._processes
    chunk_size = (len(arr_2d) + processes - 1) // processes
    chunks = [arr_2d[i:i + chunk_size] for i in range(0, len(arr_2d), chunk_size)]
    
    with Pool(processes) as pool:
        results = pool.starmap(
            process_sample,
            [(chunk, mechanism_file, pressure, transport_indices) for chunk in chunks]
        )
    
    results = np.vstack(results)
    new_dim = 6 + len(transport_species_names)
    column_names = ["T", "mu", "psi", "alpha", "cp", "mean_molecular_weight"] + \
                   [f"rhoD_{name}" for name in transport_species_names]
    return results.reshape(arr.shape[:-1] + (new_dim,)), column_names