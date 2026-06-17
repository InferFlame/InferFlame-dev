#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import cantera as ct
import numpy as np
from two_gas_mixing import *

def generate_z_temp_table(fuel, oxidizer, T_fuel=300.0, T_oxidizer=300.0, P=101325., 
                        mech='gri30.yaml', num_points=100):
    gas_fuel = ct.Solution(mech)
    gas_oxidizer = ct.Solution(mech)
    gas_fuel.TPX = T_fuel, P, fuel
    gas_oxidizer.TPX = T_oxidizer, P, oxidizer
    z_array = np.linspace(0, 1, num_points) ** 2
    temp_array = np.zeros_like(z_array)
    for i, z in enumerate(z_array):
        m_fuel = z
        m_oxidizer = 1 - z
        gas_mix = adiabatic_mixing(gas_fuel, gas_oxidizer, m_fuel, m_oxidizer, mech)
        gas_mix.equilibrate('HP')
        temp_array[i] = gas_mix.T
    return z_array, temp_array

def get_z_temp_intervals(z_array, temp_array, low_temp_threshold, num_points):
    peak_idx = np.argmax(temp_array)
    z_up = z_array[:peak_idx+1]
    T_up = temp_array[:peak_idx+1]
    z_down = z_array[peak_idx:]
    T_down = temp_array[peak_idx:]
    up_idx = np.argsort(T_up)
    down_idx = np.argsort(T_down)
    T_up_sampled = np.linspace(max(low_temp_threshold, np.min(T_up)), np.max(T_up), num_points)
    T_down_sampled = np.linspace(np.max(T_down), max(low_temp_threshold, np.min(T_down)), num_points)
    z_up_sampled = np.interp(T_up_sampled, T_up[up_idx], z_up[up_idx])
    z_down_sampled = np.interp(T_down_sampled, T_down[down_idx], z_down[down_idx])
    return (z_up_sampled, T_up_sampled), (z_down_sampled, T_down_sampled)

def get_free_flame_boundary(fuel, oxidizer, T_fuel, T_oxidizer, P, temperature_limit, n_points, mech):
    z_array, temp_array = generate_z_temp_table(
        fuel, oxidizer, T_fuel=T_fuel, T_oxidizer=T_oxidizer, P=P, mech=mech, num_points=200)
    return get_z_temp_intervals(z_array, temp_array, temperature_limit, n_points)