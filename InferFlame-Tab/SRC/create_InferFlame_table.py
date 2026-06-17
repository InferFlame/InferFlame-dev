#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import cantera as ct
import numpy as np
from interpolate import *
from compute_thermo_properties import *
from integrate_InferFlame_table import *
from get_mixture_fraction_coeff import *
from regrid import *
from three_stream_mixFrac import compute_alpha_matrix
from write_binary_data import *
import tomli
import time
import re
import os
import sys
from read_config import *

if __name__ == "__main__":
    priority = {"Z2": 1, "Z": 2, "PV": 4, "He": 3}
    config_path = get_config_path()
    print(f"{config_path}")
    
    with open(config_path, "rb") as f:
        config = tomli.load(f)

    mech = config["paths"]["reaction_mechanism"]
    flame_type = config["sim"]["flame_type"]
    three_stream_enabled = config['sim']['three_stream_enabled']
    adiabatic_enabled = config['sim'].get('adiabatic', False)

    save_path_root = build_save_path(config, flame_type)
    print(f"{save_path_root}")
    
    output_dir = save_path_root + "Tab_Re"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"{output_dir}")
    
    interpolate_config = config
    if "interpolate" in config:
        interpolate_config = config["interpolate"]
    
    species_names = interpolate_config.get("species_list", {}).get("species", [])
    if not species_names and "interpolate_species_list" in config:
        species_names = config["interpolate_species_list"].get("species", [])

    excluded_variables = config.get("excluded_variables", {}).get("variables", [])
    
    source_term_names = config.get("source_species", {}).get("species", [])
    transport_species_names = config.get("transport_species", {}).get("species", [])
    prod_and_cons_species_names = config.get("prod_and_cons_species", {}).get("species", [])
    
    save_path = save_path_root
    print(f"{save_path}")

    gas = ct.Solution(mech)
    flame = initialize_flame(flame_type, gas)

    source_term_indices = np.array([gas.species_index(species) for species in source_term_names])
    prod_and_cons_indices = np.array([gas.species_index(species) for species in prod_and_cons_species_names])

    if three_stream_enabled:
        CONTROL_VARIABLES = ["Z2", "He", "Z", "PV"]
        if "Counterflow" in flame_type or "counterflow" in flame_type:
            CONTROL_VARIABLES = ["Z2", "He", "PV", "Z"]
    else:
        if adiabatic_enabled:
            if "Counterflow" in flame_type or "counterflow" in flame_type:
                CONTROL_VARIABLES = ["PV", "Z"]
            else:
                CONTROL_VARIABLES = ["Z", "PV"]
        else:
            if "Counterflow" in flame_type or "counterflow" in flame_type:
                CONTROL_VARIABLES = ["He", "PV", "Z"]
            else:
                CONTROL_VARIABLES = ["He", "Z", "PV"]
    print(f"variables: {CONTROL_VARIABLES}")

    grid_points_config = {}
    if "interpolate_grid_points" in config:
        grid_points_config = config["interpolate_grid_points"]
    elif "grid_points" in interpolate_config:
        grid_points_config = interpolate_config["grid_points"]
    
    GRID_POWER = {}
    if "interpolate_grid_power" in config:
        GRID_POWER = config["interpolate_grid_power"]
    elif "grid_power" in interpolate_config:
        GRID_POWER = interpolate_config["grid_power"]
    
    GRID_POINTS = {}
    for var in CONTROL_VARIABLES:
        if var == "PV":
            if "PV" in grid_points_config:
                target_num = grid_points_config["PV"]
                original_pv_data = np.array([
                    0.000000000E+00, 5.625000000E-02, 1.125000000E-01, 1.687500000E-01, 2.250000000E-01,
                    2.812500000E-01, 3.375000000E-01, 3.937500000E-01, 4.500000000E-01, 5.062500000E-01,
                    5.625000000E-01, 6.187500000E-01, 6.750000000E-01, 7.312500000E-01, 7.875000000E-01,
                    8.437500000E-01, 9.000000000E-01, 9.508132748E-01, 9.604275079E-01, 9.668740305E-01,
                    9.718608224E-01, 9.759835686E-01, 9.795270729E-01, 9.826516818E-01, 9.854574013E-01,
                    9.880111737E-01, 9.903602004E-01, 9.925391181E-01, 9.945741609E-01, 9.964857158E-01,
                    9.982899681E-01, 1.000000000E+00
                ])
                original_x = np.linspace(0.0, 1.0, len(original_pv_data))
                target_x = np.linspace(0.0, 1.0, target_num)
                interpolated_pv = np.interp(target_x, original_x, original_pv_data)
                GRID_POINTS[var] = interpolated_pv
        else:
            if var in grid_points_config:
                num_points = grid_points_config[var]
                power = GRID_POWER.get(var, 1.0)
                GRID_POINTS[var] = np.linspace(0., 1., num_points) ** power

    priority_values = np.array([priority[x] for x in CONTROL_VARIABLES if x in priority])
    sorted_control_variables_index = np.argsort(priority_values)

    pv_coefficients = np.zeros(len(gas.species()))
    pv_coeff_config = {}
    if "interpolate_pv_coefficients" in config:
        pv_coeff_config = config["interpolate_pv_coefficients"]
    elif "pv_coefficients" in interpolate_config:
        pv_coeff_config = interpolate_config["pv_coefficients"]
    for species, coefficient in pv_coeff_config.items():
        pv_coefficients[gas.species_index(species)] = coefficient

    P_ = config['thermo']['pressure']
    fu = ct.Solution(mech)
    fu.TPX = config['stream_temperature']['fuel'], P_, config['stream_species']['fuel']
    ox = ct.Solution(mech)
    ox.TPX = config['stream_temperature']['oxidizer'], P_, config['stream_species']['oxidizer']
    
    if three_stream_enabled and 'dilution' in config['stream_temperature']:
        di = ct.Solution(mech)
        di.TPX = config['stream_temperature']['dilution'], P_, config['stream_species']['dilution']
        H_adiabatic = [di.enthalpy_mass, fu.enthalpy_mass, ox.enthalpy_mass]
        alpha = compute_alpha_matrix(mech, 
            config['stream_species']['dilution'],
            config['stream_species']['fuel'], 
            config['stream_species']['oxidizer'],
        )[0]
        z2_coefficients, z_coefficients, z_const = alpha[0], alpha[1], 0.
    else:
        H_adiabatic = [ox.enthalpy_mass, fu.enthalpy_mass]
        z_coefficients, z_const = mixture_fraction_coeff(mech, fu, ox)
        if len(transport_species_names) > 0:
            for i, name in enumerate(fu.species_names):
                if name not in transport_species_names:
                    z_coefficients[i] = 0.   

    control_settings = []
    boundary_control = {}
    if "interpolate_boundary_control" in config:
        boundary_control = config["interpolate_boundary_control"]
    elif "boundary_control" in interpolate_config:
        boundary_control = interpolate_config["boundary_control"]
    
    for var in CONTROL_VARIABLES:
        min_key = var + '_min'
        has_min = min_key in boundary_control
        min_val = boundary_control.get(min_key, 0.0) if has_min else 0.0
        max_key = var + '_max'
        has_max = max_key in boundary_control
        max_val = boundary_control.get(max_key, 0.0) if has_max else 0.0
        control_settings.append((has_min, has_max, min_val, max_val))
        
    control_variables_coefficient = [
        pv_coefficients if var == "PV" else  
        z_coefficients if var == "Z" else 
        (z2_coefficients if three_stream_enabled and var == "Z2" else np.zeros(len(gas.species())))
        for var in CONTROL_VARIABLES
    ]
    control_variables_constant = [z_const if var == "Z" else 0. for var in CONTROL_VARIABLES]

    InferFlame_data = interpolate_nd_InferFlametable(
        save_path, 0, [GRID_POINTS[var] for var in CONTROL_VARIABLES],
        CONTROL_VARIABLES, control_variables_coefficient, control_variables_constant, flame_type, gas,
        prod_and_cons_indices, source_term_indices, H_adiabatic, control_settings
    )

    cv_size = InferFlame_data.ndim - 1
    CONTROL_VARIABLES = [CONTROL_VARIABLES[i] for i in sorted_control_variables_index]
    InferFlame_data[..., :cv_size] = InferFlame_data[..., sorted_control_variables_index]
    InferFlame_data = np.transpose(InferFlame_data, np.concatenate((sorted_control_variables_index, [cv_size])))

    base_vars = [f"CV{i}" for i in range(cv_size)]
    source_vars = [f"SOURCE_{name}" for name in source_term_names]
    prod_cons_vars = [f"PROD_{name}" for name in prod_and_cons_species_names] + [f"CONS_{name}" for name in prod_and_cons_species_names]
    pv_source_var = [f'SOURCE_CV{CONTROL_VARIABLES.index("PV")}'] if "PV" in CONTROL_VARIABLES else []
    hrr_var = ["HRR"]
    he_var = ["He"] 

    InferFlame_variable_names_but_species = np.concatenate((
        base_vars, source_vars, prod_cons_vars, pv_source_var, hrr_var, he_var
    ))
    InferFlame_variable_names = np.concatenate((InferFlame_variable_names_but_species, gas.species_names))

    grid_points = [GRID_POINTS[var] for var in CONTROL_VARIABLES]
    if three_stream_enabled and 'dilution' in config['stream_temperature']:
        for i in range(len(grid_points[0])):
            InferFlame_data_3d = InferFlame_data[i, ..., 1:].copy()
            InferFlame_data[i, ..., 1:] = Z_H_regrid(InferFlame_data_3d, grid_points[1:])
    elif not adiabatic_enabled:
        InferFlame_data_2d = InferFlame_data.copy()
        InferFlame_data = Z_H_regrid(InferFlame_data_2d, grid_points)
    
    if config['H_options'].get('H_extrapolate', False) and not adiabatic_enabled:
        H_min = np.min(InferFlame_data[..., CONTROL_VARIABLES.index('He')])
        He_index = np.where(InferFlame_variable_names == 'He')[0]
        if  three_stream_enabled:
            for i in range(len(grid_points[0])):
                InferFlame_data_3d = InferFlame_data[i, ..., 1:].copy()
                InferFlame_data[i, ..., 1:] = extrapolate_H(InferFlame_data_3d, grid_points[1:], H_min, He_index - 1)
        else:
            InferFlame_data_2d = InferFlame_data.copy()
            InferFlame_data = extrapolate_H(InferFlame_data_2d, grid_points, H_min, He_index)

    source_factor = InferFlame_data[..., -1]
    InferFlame_data = InferFlame_data[..., :-1]
    
    print("Calculating thermo!")
    start_time = time.time()
    thermo_data, thermo_data_name = compute_thermo(
        arr=InferFlame_data[..., -1-gas.n_species:],
        mechanism_file=mech,
        pressure=config["thermo"]["pressure"],
        transport_species_names=transport_species_names
    )
    end_time = time.time()
    print(f"Thermo calculation time taken: {end_time - start_time} seconds")

    selected_variable_names = np.concatenate((InferFlame_variable_names_but_species, species_names))
    selected_indices = [np.where(InferFlame_variable_names == var)[0][0] for var in selected_variable_names]
    selected_InferFlame_data = InferFlame_data[..., selected_indices]
    InferFlame_data = np.concatenate((selected_InferFlame_data, thermo_data, source_factor[..., np.newaxis]), axis=-1)
    InferFlame_variable_names = np.concatenate((selected_variable_names, thermo_data_name))

    source_factor = InferFlame_data[..., -1]
    InferFlame_data = InferFlame_data[..., :-1]

    if "PV" in CONTROL_VARIABLES:
        PV_index = CONTROL_VARIABLES.index('PV')
        for i, name in enumerate(InferFlame_variable_names):
            if re.search(r"SOURCE|PROD|CONS|HRR", name) and config['source_options'].get('source_interpolation', False) == False:
                InferFlame_data[..., i] = InferFlame_data[..., i] * source_factor + 1e-10
                slices = (slice(None),) * PV_index
                InferFlame_data[slices + (slice(-1, None), i)] *= 0.
    
    print(f"variables: {InferFlame_variable_names}")

    cv_coeff_path = os.path.join(output_dir, 'cv_coeff.txt')
    with open(cv_coeff_path, 'w') as file:
        for i, sub_list in enumerate(control_variables_coefficient):
            if any(sub_list):
                file.write(f"CV{i}\n")
                file.write("{\n")
                file.write("    coeffs\n")
                file.write("    {\n")
                data = {}
                for j, value in enumerate(sub_list[:-1]):
                    if value == 0.: continue
                    key = fu.species_names[j]
                    data[key] = value
                for key, value in data.items():
                    file.write(f"\t\t{key}        {value};\n")
                file.write("    }\n")
                file.write(f"    constant        {control_variables_constant[i]};\n")
                file.write("}\n")

    beta_pdf_config = {}
    if "interpolate_beta_pdf" in config:
        beta_pdf_config = config["interpolate_beta_pdf"]
    elif "beta_pdf" in interpolate_config:
        beta_pdf_config = interpolate_config["beta_pdf"]
    
    if beta_pdf_config and "PV" in CONTROL_VARIABLES:
        print("Integrating InferFlame table with Beta PDF!")
        start_time = time.time() 

        if "PV" in beta_pdf_config:
            PV_index = CONTROL_VARIABLES.index('PV')
            sourcePV_index = np.where(np.array(InferFlame_variable_names) == f'SOURCE_CV{PV_index}')[0][0]
            YWI = InferFlame_data[..., PV_index] * InferFlame_data[..., sourcePV_index]
            InferFlame_data = np.concatenate((InferFlame_data, YWI[..., np.newaxis]), axis=-1)
            InferFlame_variable_names = np.concatenate((InferFlame_variable_names, ['YWI']))

        variables_to_process = ["Z2", "Z", "PV"]
        for var_name in variables_to_process:
            if var_name in beta_pdf_config and var_name in CONTROL_VARIABLES:
                new_var_name = f'var{var_name}'
                CONTROL_VARIABLES.insert(CONTROL_VARIABLES.index(var_name) + 1, new_var_name)
                InferFlame_data, new_grid_points, InferFlame_variable_names = integrate_InferFlame_data(
                    InferFlame_data=InferFlame_data,
                    grid_points=grid_points,
                    InferFlame_variable_names=InferFlame_variable_names,
                    index_to_integrate=CONTROL_VARIABLES.index(var_name),
                    num_of_xvar_dim=beta_pdf_config[var_name],
                )
                grid_points.insert(CONTROL_VARIABLES.index(new_var_name), new_grid_points)

        end_time = time.time()
        print(f"Beta PDF integration time taken: {end_time - start_time} seconds")

    if len(excluded_variables) > 0:
        indices_to_delete = []
        actually_deleted = []
        for var in excluded_variables:
            if var in InferFlame_variable_names:
                idx = np.where(InferFlame_variable_names == var)[0][0]
                indices_to_delete.append(idx)
                actually_deleted.append(var)
        
        if len(indices_to_delete) > 0:
            indices_to_delete_sorted = sorted(indices_to_delete, reverse=True)
            
            InferFlame_data = np.delete(InferFlame_data, indices_to_delete_sorted, axis=-1)
            InferFlame_variable_names = np.delete(InferFlame_variable_names, indices_to_delete_sorted)
            
            print(f"{len(actually_deleted)} {actually_deleted}")
        else:
            print("excluded_variables variablesdoes not existvariables.")

    database_path = os.path.join(output_dir, 'database')
    np.savez(
        database_path,
        InferFlame_data=InferFlame_data,
        grid_points=np.array(grid_points, dtype='object'),
        InferFlame_variable_names=InferFlame_variable_names
    )

    npz_file_path = os.path.join(output_dir, 'database.npz')
    bin_path = os.path.join(output_dir, 'database')
    write_binary_fg_data(npz_file_path, bin_path)

    if os.path.exists(npz_file_path):
        os.remove(npz_file_path)
        print(f"{npz_file_path}")

    print(f"post-processing,{output_dir}")