#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
# import pandas as pd
import cantera as ct
import logging
import sys
import shutil
from pathlib import Path
import re, os

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.basicConfig(stream=sys.stdout)

class FlameExtinguished(Exception):
    pass

def process_saved_files(output_path, f, T_limit):
    numbers = []
    for file in Path(output_path).iterdir():
        if file.is_file() and file.name.endswith('.h5'):
            match = re.search(r'\d{5}', file.name)
            if match:
                file_num = int(match.group())
                numbers.append((file_num, file))

    sorted_files = sorted(numbers, key=lambda x: x[0])

    maxT_n = []  
    results = []  
    valid_file_numbers = []

    temperature_decreasing = True
    for file_num, file_path in sorted_files:
        f.restore(str(file_path))
        max_temp = np.max(f.T)
        
        if maxT_n and max_temp >= maxT_n[-1]:
            print(f"{file_path.name} {max_temp} >= {maxT_n[-1]}")
            os.remove(file_path)
            print(f"{file_path.name}")
            continue
            
        maxT_n.append(max_temp)
        results.append((file_path.name, max_temp))
        valid_file_numbers.append(file_num)

    # if not temperature_decreasing or len(maxT_n) < 2 or maxT_n[-2] > T_limit + 100 or maxT_n[0] < T_limit + 80:
    if not temperature_decreasing or len(maxT_n) < 2 or maxT_n[0] < T_limit + 80:
        shutil.rmtree(output_path)
        return

    if maxT_n and valid_file_numbers:
        fig3 = plt.figure()
        ax3 = fig3.add_subplot(1, 1, 1)
        ax3.set_xlabel(r'$z$')
        ax3.set_ylabel(r'maxT')
        ax3.plot(valid_file_numbers, maxT_n)
        fig3.savefig(output_path / "figure_T_Z.png")

    _path = output_path / "temperature_results.txt"
    with open(_path, 'w') as f_out:
        for filename, temp in results:
            f_out.write(f"{filename}\n")    
            f_out.write(f"{temp}\n")        
            f_out.write("\n")

def find_second_last_h5(directory):
    if not Path(directory).exists():
        return None
    
    numbers = []
    for file in Path(directory).iterdir():
        if file.is_file() and file.name.endswith('.h5'):
            match = re.search(r'\d{5}', file.name)
            if match:
                numbers.append((int(match.group()), file))

    if len(numbers) >= 2:
        second_last = sorted(numbers, key=lambda x: x[0])[-2]
        return second_last[1]
    return None

def diffusion_flame_calculation(fuel, T_fuel, oxidizer, T_oxidizer,
        P, mechanism, save_path, solve = True,  DD_enabled = False, soret_enabled = False):
    reaction_mechanism = mechanism

    T_limit = 1200

    def names(test):
        file_name = output_path / f"{test}.h5".replace("-", "_").replace("/", "_")
        return file_name, "solution"

    output_path = Path() / save_path
    inlet_velocity = 0.1
    domain_length = 1.2
    n = 0

    velocity_amp = 1.05
    strain_rate_max_inc = 200
    ################################################################################################
    # Start initial flamelet Interation
    print("Initial iteration ", n+1,": with strain rate: ", inlet_velocity * 2. / domain_length)
    fu = ct.Solution(reaction_mechanism)
    fu.X = fuel
    fu.TP = T_fuel, P
    Ox = ct.Solution(reaction_mechanism)
    Ox.X = oxidizer
    Ox.TP = T_oxidizer, P

    gas = ct.Solution(reaction_mechanism)
    gas.TPX = fu.TPX
    width = domain_length  

    for i in range(1):
        f = ct.CounterflowDiffusionFlame(gas, width=width)
        
        f.soret_enabled = soret_enabled
        if DD_enabled:
            f.transport_model = 'mixture-averaged'
        else:
            f.transport_model = 'unity-Lewis-number'

        f.P = fu.P
        f.fuel_inlet.mdot =  inlet_velocity * fu.density # kg/m^2/s
        f.fuel_inlet.Y = fu.Y
        f.fuel_inlet.T =  fu.T
        f.oxidizer_inlet.mdot = inlet_velocity * Ox.density  # kg/m^2/s
        f.oxidizer_inlet.Y = Ox.Y
        f.oxidizer_inlet.T = Ox.T  
        f.set_refine_criteria(ratio=2.0, slope=0.08, curve=0.08, prune=0.03)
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
        f.fuel_inlet.mdot =  inlet_velocity * fu.density
        f.oxidizer_inlet.mdot = inlet_velocity * Ox.density 

        prev_value = inlet_velocity * 2.0 / domain_length

        this_velocity_mag = min((strain_rate_max_inc + prev_value) / prev_value, velocity_amp)

        inlet_velocity *= this_velocity_mag

        if not solve:
            file_name, entry = names(f"strain-loop/{10000:02d}")
            output_path.mkdir(parents=True, exist_ok=True)
            f.save(file_name, name=entry, description=f"strain rate iteration {10000}", overwrite=True)
            return
        try:
            f.solve(loglevel=0, auto=True)
            # f.solve()
            temperature_limit_extinction = max(f.fuel_inlet.T, f.oxidizer_inlet.T) + 0.01 # K
            if np.max(f.T) < temperature_limit_extinction:
                return
            if abs(f.mixture_fraction('Bilger')[-1] > 1e-9) or abs(f.mixture_fraction('Bilger')[0] < 1 - 1e-8):
                print("The flame is too thick compare with the domain!!!")  
                if n == 0:
                    shutil.rmtree(output_path)
                return
            file_name, entry = names(f"strain-loop/{n:05d}")
            output_path.mkdir(parents=True, exist_ok=True)
            f.save(file_name, name=entry, description=f"strain rate iteration {n}", overwrite=True)
            n += 1
        except ct.CanteraError as e:
            print('Error occurred while solving:', e)
################################################################################################
    # Start two point control Interation
    strain_factor = 1.2
    exp_d_a = - 1. / 2.
    exp_u_a = 1. / 2.
    exp_V_a = 1.
    exp_lam_a = 2.
    exp_mdot_a = 1. / 2.

    # Do the strain rate loop
    while np.max(f.T) > temperature_limit_extinction:
        print('strain rate iteration with strain rate:', n+1)
        # Create an initial guess based on the previous solution
        # Update grid
        f.flame.grid *= strain_factor ** exp_d_a
        normalized_grid = f.grid / (f.grid[-1] - f.grid[0])
        # Update mass fluxes
        f.fuel_inlet.mdot *= strain_factor ** exp_mdot_a
        f.oxidizer_inlet.mdot *= strain_factor ** exp_mdot_a
        # Update velocities
        f.set_profile('velocity', normalized_grid,
                    f.velocity * strain_factor ** exp_u_a)
        f.set_profile('spread_rate', normalized_grid,
                    f.spread_rate * strain_factor ** exp_V_a)
        # Update pressure curvature
        f.set_profile('lambda', normalized_grid, f.L * strain_factor ** exp_lam_a)
        try:
            f.solve(loglevel=0)
            temperature_limit_extinction = max(f.fuel_inlet.T, f.oxidizer_inlet.T) + 0.01 # K
            if abs(f.mixture_fraction('Bilger')[-1] > 1e-9) or abs(f.mixture_fraction('Bilger')[0] < 1 - 1e-8):
                print("The flame is too thick compare with the domain!!!")  
                process_saved_files(output_path, f, T_limit)
                return
            if np.max(f.T) < temperature_limit_extinction:
                file_name, entry = names(f"strain-loop/{10000:05d}")
                f.save(file_name, name=entry, description=f"strain rate iteration {10000}", overwrite=True)
                break
            file_name, entry = names(f"strain-loop/{n:05d}")
            f.save(file_name, name=entry, description=f"strain rate iteration {n}", overwrite=True)
            n += 1
        except ct.CanteraError as e:
            print('Error occurred while solving:', e)
            break
    ################################################################################################
    # Start two point control Interation
    n_max = 1000
    n = max(0, n-2)
    file_name, entry = names(f"strain-loop/{n:05d}")
    f.restore(file_name, name=entry)
    initial_spacing = 0.6
    unstable_spacing = 0.95
    # Amount to adjust temperature at the control point each step [K]
    temperature_increment = 10
    max_increment = 100
    # Try to keep T_max from changing more than this much each step [K]
    target_delta_T_max = temperature_increment
    # Stop after this many successive errors
    max_error_count = 4
    error_count = 0
    # Stop after any failure if the strain rate has dropped to this fraction of the maximum
    strain_rate_tol = 0.16
    f.two_point_control_enabled = True
    # Prevent two point control from finding solutions with negative inlet velocities
    f.flame.set_bounds(spread_rate=(-1e-5, 1e20))
    f.max_time_step_count = 400
    T_max = max(f.T)
    a_max = strain_rate = f.strain_rate('max')
    data = []  # integral output quantities for each step
    logger.info('Starting two-point control')
    for i in range(n_max):
        print("Two points control iteration ", n+1," with strain rate: ", f.strain_rate('mean'), " and temperature: ", np.max(f.T))
        # print("current value: "+ val_w)
        if strain_rate > 0.98 * a_max:
            spacing = initial_spacing
        else:
            spacing = unstable_spacing
        control_temperature = np.min(f.T) + spacing*(np.max(f.T) - np.min(f.T))
        # Store the flame state in case the iteration fails and we need to roll back
        backup_state = f.to_array()
        logger.debug(f'Iteration {i}: Control temperature = {control_temperature:.2f} K')
        f.set_left_control_point(control_temperature)
        f.set_right_control_point(control_temperature)
        # This decrement is what drives the two-point control. If failure
        # occurs, try decreasing the decrement.
        f.left_control_point_temperature -= temperature_increment
        f.right_control_point_temperature -= temperature_increment
        f.clear_stats()
        if (f.left_control_point_temperature < f.fuel_inlet.T + 40
            or f.right_control_point_temperature < f.oxidizer_inlet.T + 40
        ):
            logger.info("SUCCESS! Stopping because control point temperature is "
                        "sufficiently close to inlet temperature.")
            break
        try:
            f.solve(loglevel=0)
            if abs(max(f.T) - T_max) < 0.8 * target_delta_T_max:
                # Max temperature is changing slowly. Try a larger increment next step
                temperature_increment = min(temperature_increment + 2, max_increment, temperature_increment*2.)
            elif abs(max(f.T) - T_max) > target_delta_T_max:
                # Max temperature is changing quickly. Scale down increment for next step
                temperature_increment *= 0.8 * target_delta_T_max / (abs(max(f.T) - T_max))
            # error_count -= 1
        except ct.CanteraError as err:
            logger.debug(err)
            # Restore the previous solution and try a smaller temperature increment for the
            # next iteration
            f.from_array(backup_state)
            temperature_increment = 0.5 * temperature_increment
            if temperature_increment < 0.05 or np.max(f.strain_rate('max') < strain_rate_tol * a_max) or error_count >= max_error_count:
                break
            error_count += 1
            logger.warning(f"Solver did not converge on iteration {n}. Trying again with "
                        f"dT = {temperature_increment:.4f}")
            logger.warning(f"Current strain rate: {f.strain_rate('mean')}. ")
            # print("current value: "+ val_w)
            continue
        file_name, entry = names(f"strain-loop/{n:05d}")
        # if abs(f.Y[gas.species_index('O2')][0]) > 1e-10 or abs(f.Y[gas.species_index('CH4')][-1] > 1e-10):
        if abs(f.mixture_fraction('Bilger')[-1] > 1e-9) or abs(f.mixture_fraction('Bilger')[0] < 1 - 1e-8):
            print("The flame is too thick compare with the domain!!!")  
            break
        if  np.max(f.T) < T_limit:
            break
        if  T_max > np.max(f.T) + 8.:
            n += 1
            f.save(file_name, name=entry, description=f"strain rate iteration {n}", overwrite=True)
        if  np.max(f.strain_rate('max') < strain_rate_tol * a_max):
                break
        T_max = max(f.T)
        # print(T_max)
        T_mid = 0.5 * (min(f.T) + max(f.T))
        s = np.where(f.T > T_mid)[0][[0,-1]]
        width = f.grid[s[1]] - f.grid[s[0]]
        strain_rate = f.strain_rate('max')
        a_max = max(strain_rate, a_max)
####################################################
    #plot
    # fig3 = plt.figure()
    # ax3 = fig3.add_subplot(1, 1, 1)
    # N = n
    # n_selected = range(1, N, 1)
    # strain_rate_n, maxT_n = [], []
    # for n in n_selected:
    #     file_name, entry = names(f"strain-loop/{n:05d}")
    #     f.restore(file_name, name=entry)
    #     a_max = f.strain_rate('mean')  
    #     # strain_rate_n.append(n)
    #     maxT_n.append(np.max(f.T))
    # ax3.legend(loc=0)
    # ax3.set_xlabel(r'$z$')
    # ax3.set_ylabel(r'maxT')
    # ax3.plot(maxT_n)
    # fig3.savefig(output_path / "figure_T_Z.png")

    process_saved_files(output_path, f, T_limit)