#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import shutil
import numpy as np
import cantera as ct
import os
import time
import tomli
from pathlib import Path
from diffusion_flame import *
from free_flame import *
from two_gas_mixing import *
from multiprocessing import Pool, cpu_count
from read_config import *

if __name__ == '__main__':
    config_path = get_config_path()
    print(f"{config_path}")
    
    with open(config_path, "rb") as f:
        config = tomli.load(f)

    mech = config["paths"]["reaction_mechanism"]
    flame_type = config["sim"]["flame_type"]
    
    compute_sim_config = config["compute_sim"]
    num_of_non_adiabatic_flamelet = compute_sim_config["num_of_non_adiabatic_flamelet"]
    num_of_adiabatic_flamelet = compute_sim_config["num_of_adiabatic_flamelet"]
    T_increase = compute_sim_config["T_increase"]
    DD_enabled = compute_sim_config["DD_enabled"]
    soret_enabled = compute_sim_config["soret_enabled"]
    processor_num = compute_sim_config["processor_num"]

    stream_temp = config["stream_temperature"]
    T_oxidizer = stream_temp["oxidizer"]
    T_fuel = stream_temp["fuel"]
    
    stream_species = config["stream_species"]
    X_oxidizer = stream_species["oxidizer"]
    X_fuel = stream_species["fuel"]

    P_ = config["thermo"]["pressure"]

    if flame_type == "CounterflowDiffusionFlame":
        save_path_root = "Diff_"
    else:  # "FreeFlame"
        save_path_root = "Pre_"
    
    if DD_enabled:
        save_path_root += "DD"
    
    X_fu_processed = X_fuel.replace(',', '_').replace(':', '_')
    X_ox_processed = X_oxidizer.replace(',', '_').replace(':', '_')
    
    save_path_root += "F_" + X_fu_processed + "O_" + X_ox_processed
    
    os.makedirs(save_path_root, exist_ok=True)
    
    oxidizer, fuel = ct.Solution(mech), ct.Solution(mech) 
    oxidizer.TPX = T_oxidizer, P_, X_oxidizer
    fuel.TPX = T_fuel, P_, X_fuel

    mixture_fraction = calculate_mixture_fraction(fuel, oxidizer, mech, 1.)
    gas_mixed = adiabatic_mixing(oxidizer, fuel, 1.-mixture_fraction, mixture_fraction, mech)
    gas_mixed.equilibrate('HP')
    H_eq_high = gas_mixed.enthalpy_mass

    highest_temp = ct.Solution(mech)
    highest_temp.TPX = gas_mixed.T, gas_mixed.P, gas_mixed.X

    gas_mixed.TPX = min(oxidizer.T, fuel.T) - 20., gas_mixed.P, gas_mixed.X
    gas_mixed.equilibrate('TP')
    H_eq_low = gas_mixed.enthalpy_mass
    
    lowest_temp = ct.Solution(mech)
    lowest_temp.TPX = 1300, gas_mixed.P, gas_mixed.X
    lowest_heat_loss_ratio = (highest_temp.enthalpy_mass - lowest_temp.enthalpy_mass) / \
        (highest_temp.enthalpy_mass - gas_mixed.enthalpy_mass)
    
    highest_heat_gain_gas_ox, highest_heat_gain_gas_fu = ct.Solution(mech), ct.Solution(mech)
    highest_heat_gain_gas_ox.TPX = T_oxidizer + T_increase, P_, X_oxidizer
    highest_heat_gain_gas_fu.TPX = T_fuel + T_increase, P_, X_fuel 
    
    heat_gain_max = max(
        (highest_heat_gain_gas_ox.enthalpy_mass - oxidizer.enthalpy_mass),
        (highest_heat_gain_gas_fu.enthalpy_mass - fuel.enthalpy_mass)
        ) / (H_eq_high - H_eq_low)
    
    heat_gain_ratio = np.linspace(0., heat_gain_max, num_of_adiabatic_flamelet)
    heat_gain_ratio = heat_gain_ratio[1:]
    num_of_adiabatic_flamelet -= 1

    adiabatic_ox_X, adiabatic_ox_T = [], []
    adiabatic_fu_X, adiabatic_fu_T = [], []
    for i in range(num_of_adiabatic_flamelet):                   
        h_ox = (H_eq_high - H_eq_low) * heat_gain_ratio[i] + oxidizer.enthalpy_mass
        h_fu = (H_eq_high - H_eq_low) * heat_gain_ratio[i] + fuel.enthalpy_mass
        gas_temp = ct.Solution(mech)
        gas_temp.HPX = h_ox, P_, oxidizer.X
        adiabatic_ox_X.append(gas_temp.X)
        adiabatic_ox_T.append(gas_temp.T)
        gas_temp = ct.Solution(mech)
        gas_temp.HPX = h_fu, P_, fuel.X
        adiabatic_fu_X.append(gas_temp.X)
        adiabatic_fu_T.append(gas_temp.T)
    
    heat_gain_ratio += 1.
    heat_loss_ratio = np.concatenate([[1.0], np.linspace(lowest_heat_loss_ratio, 0., num_of_non_adiabatic_flamelet)])
    gas_oxidizer = [adiabatic_mixing(oxidizer, gas_mixed, 1. - hl, hl, mech) for hl in heat_loss_ratio]
    gas_fuel = [adiabatic_mixing(fuel, gas_mixed, 1. - hl, hl, mech) for hl in heat_loss_ratio]
    X_oxidizer_array = [_.X for _ in gas_oxidizer]
    T_oxidizer_array = [_.T for _ in gas_oxidizer]
    X_fuel_array = [_.X for _ in gas_fuel]
    T_fuel_array = [_.T for _ in gas_fuel]

    heat_loss_ratio = 1. - heat_loss_ratio

    heat_loss_ratio = np.concatenate([heat_loss_ratio, heat_gain_ratio])
    X_oxidizer_array = np.concatenate([X_oxidizer_array, adiabatic_ox_X])
    X_fuel_array = np.concatenate([X_fuel_array, adiabatic_fu_X])
    T_oxidizer_array = np.concatenate([T_oxidizer_array, adiabatic_ox_T])
    T_fuel_array = np.concatenate([T_fuel_array, adiabatic_fu_T])

    num_of_non_adiabatic_flamelet += num_of_adiabatic_flamelet

    P_array = [P_ for _ in range(num_of_non_adiabatic_flamelet + 1)]
    mech_array = [mech for _ in range(num_of_non_adiabatic_flamelet + 1)]
    save_path_array = [os.path.join(save_path_root, f"{_:.3f}") for _ in heat_loss_ratio]
    solve_array = np.concatenate(([False], [True for _ in range(num_of_non_adiabatic_flamelet)]))

    DD_enabled_array = [DD_enabled] * len(X_fuel_array)
    soret_enabled_array = [soret_enabled] * len(X_fuel_array)

    args_list = list(zip(X_fuel_array, T_fuel_array, X_oxidizer_array, T_oxidizer_array,
                        P_array, mech_array, save_path_array, solve_array,
                        DD_enabled_array, soret_enabled_array))
    
    start_time = time.time()

    with Pool(processes=cpu_count() if processor_num == -1 else processor_num) as pool:
        if flame_type == "CounterflowDiffusionFlame":
            result = pool.starmap_async(diffusion_flame_calculation, args_list)
        elif flame_type == 'FreeFlame':
            result = pool.starmap_async(free_flame_calculation, args_list)
        print("All tasks have been submitted asynchronously. Waiting for them to complete...")
        result.get()  # Block the main program until all tasks are done
        print("All tasks have completed. The main program continues.")
    end_time = time.time()
    print(f"time taken: {end_time - start_time} s")