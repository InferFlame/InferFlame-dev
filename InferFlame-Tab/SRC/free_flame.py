#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import os
# import pandas as pd
import cantera as ct
import logging
import sys
from pathlib import Path
from free_flame_boundary_generation import *

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.basicConfig(stream=sys.stdout)

class FlameExtinguished(Exception):
    pass

def free_flame_calculation(fuel, T_fuel, oxidizer, T_oxidizer, P, mechanism,
                            save_path, solve = True, DD_enabled = False, soret_enabled = False):
    
    output_path = Path() / save_path
    os.makedirs(output_path, exist_ok=True)

    if not solve:
        gas = ct.Solution(mechanism)
        gas.TPX = T_fuel, P, fuel
        f = ct.FreeFlame(gas, width=0.3)
        case_name = f"flame_fu_{0.:.4f}"
        output_file = output_path / f"{case_name}.h5"
        f.save(output_file)
        return

    lean_boundary, rich_boundary = get_free_flame_boundary(fuel, oxidizer, T_fuel, T_oxidizer, P, 1100., 60, mechanism)
    fuel_mass_fractions = np.concatenate((lean_boundary[0], rich_boundary[0][1:]), axis=0)
    mixture_fraction_not_solved = []
    if fuel_mass_fractions[0] > 1e-7:
        mixture_fraction_not_solved.append(0.)
    if fuel_mass_fractions[-1] < 1. - 1e-7:
        mixture_fraction_not_solved.append(1.)
    
    for fu in mixture_fraction_not_solved:

        gas_fuel = ct.Solution(mechanism)
        gas_oxidizer = ct.Solution(mechanism)
        gas_fuel.TPX = T_fuel, P, fuel
        gas_oxidizer.TPX = T_oxidizer, P, oxidizer
        premixed_gas = adiabatic_mixing(gas_fuel, gas_oxidizer, fu, 1 - fu, mechanism)

        f = ct.FreeFlame(premixed_gas, width=0.3)
        case_name = f"flame_fu_{fu:.4f}"
        output_file = output_path / f"{case_name}.h5"
        f.save(output_file)
    
    for i, fu in enumerate(fuel_mass_fractions):
        gas_fuel = ct.Solution(mechanism)
        gas_oxidizer = ct.Solution(mechanism)
        gas_fuel.TPX = T_fuel, P, fuel
        gas_oxidizer.TPX = T_oxidizer, P, oxidizer
        premixed_gas = adiabatic_mixing(gas_fuel, gas_oxidizer, fu, 1 - fu, mechanism)
        
        try:
            f = ct.FreeFlame(premixed_gas, width=0.3)
            f.set_refine_criteria(ratio=3, slope=0.06, curve=0.12)

            f.soret_enabled = soret_enabled
            if DD_enabled:
                f.transport_model = 'mixture-averaged'
            else:
                f.transport_model = 'unity-Lewis-number'
                
            f.flame.set_steady_tolerances(
                T=(1.0e-10, 1.0e-10),  
                Y=(1.0e-10, 1.0e-10),
                spread_rate=(1.0e-10, 1.0e-10),
                velocity=(1.0e-10, 1.0e-10)    
            )
            f.flame.set_transient_tolerances(
                T=(1.0e-10, 1.0e-10),  
                Y=(1.0e-10, 1.0e-10),
                spread_rate=(1.0e-10, 1.0e-10),
                velocity=(1.0e-10, 1.0e-10)
            )
            
            f.solve(loglevel=0, auto=True)
            
            case_name = f"flame_fu_{fu:.4f}"
            output_file = output_path / f"{case_name}.h5"
            f.save(output_file)
            
            logger.info(f"Successfully solved and saved case: {case_name}")
            
        except Exception as e:
            logger.error(f"Failed to solve flame for fuel mass fraction {fu:.4f}: {str(e)}")
            raise FlameExtinguished(f"Flame extinguished for fuel mass fraction {fu:.4f}")

    