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
import sys
from pathlib import Path
from diffusion_flame import *
from free_flame import *
from two_gas_mixing import *
from read_config import *

if __name__ == '__main__':
    config_path = get_config_path()
    print(f"{config_path}")
    
    with open(config_path, "rb") as f:
        config = tomli.load(f)

    mech = config["paths"]["reaction_mechanism"]
    flame_type = config["sim"]["flame_type"]
    compute_sim_config = config["compute_sim"]
    DD_enabled = compute_sim_config["DD_enabled"]
    soret_enabled = compute_sim_config["soret_enabled"]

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
    
    save_path_root += "F_" + X_fu_processed + "O_" + X_ox_processed + "_ad"
    
    os.makedirs(save_path_root, exist_ok=True)

    oxidizer, fuel = ct.Solution(mech), ct.Solution(mech) 
    oxidizer.TPX = T_oxidizer, P_, X_oxidizer
    fuel.TPX = T_fuel, P_, X_fuel

    X_fuel_val = fuel.X
    T_fuel_val = fuel.T
    X_oxidizer_val = oxidizer.X
    T_oxidizer_val = oxidizer.T
    P_val = P_
    mech_val = mech
    save_path_val = save_path_root
    DD_enabled_val = DD_enabled
    soret_enabled_val = soret_enabled

    start_time = time.time()
    print("..")

    if flame_type == "CounterflowDiffusionFlame":
        diffusion_flame_calculation(
            X_fuel_val, T_fuel_val,
            X_oxidizer_val, T_oxidizer_val,
            P_val, mech_val,
            save_path_val, True,
            DD_enabled_val, soret_enabled_val
        )
    elif flame_type == 'FreeFlame':
        free_flame_calculation(
            X_fuel_val, T_fuel_val,
            X_oxidizer_val, T_oxidizer_val,
            P_val, mech_val,
            save_path_val, True,
            DD_enabled_val, soret_enabled_val
        )

    print("Flamelet calculation completed")
    end_time = time.time()
    print(f"{end_time - start_time:.2f} s")
