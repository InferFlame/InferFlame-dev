#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import os
import numpy as np
from scipy.interpolate import interp1d
import cantera as ct
from multiprocessing import Pool, cpu_count

def initialize_flame(flame_type, gas):
    if flame_type == 'FreeFlame':
        return ct.FreeFlame(gas)
    elif flame_type == 'CounterflowDiffusionFlame':
        return ct.CounterflowDiffusionFlame(gas)
    elif flame_type == 'CounterflowPremixedFlame':
        return ct.CounterflowPremixedFlame(gas)
    else:
        raise ValueError("Unsupported flame type")

def filter_and_interpolate(level, x_normalized, data, regird=False, control_settings = (False, False, 1. ,1.)):
    if np.ndim(data) == 1:
        data = np.vstack([data.copy(), data.copy()])
    x_original = data[:, level]

    if x_original[-1] <= x_original[0]:
        x_original = x_original[::-1]
        data = data[::-1]

    if abs(x_original[-1] - x_original[0]) < 1e-10:
        x_original = np.linspace(x_original[0], x_original[0] + 1e-12, len(x_original))
        data[:, level] = x_original
    
    filtered_indices = [0]
    prev = x_original[0]
    last_value = x_original[-1]
    
    for i in range(1, len(x_original) - 1):
        current = x_original[i]
        if prev < current < last_value:
            filtered_indices.append(i)
            prev = current
    filtered_indices.append(len(x_original) - 1)
    
    filtered_x = x_original[filtered_indices]
    filtered_data = data[filtered_indices]

    has_min, has_max, min_val, max_val = control_settings
    
    min_val = max(min_val, np.min(filtered_x)) if has_min else np.min(filtered_x)
    max_val = min(max_val, np.max(filtered_x)) if has_max else np.max(filtered_x)

    x_new = x_normalized * (1. - 1e-12) * (max_val - min_val) + min_val
    
    interpolated_data = np.zeros((len(x_new), data.shape[1]))
    for col in range(data.shape[1]):
        f = interp1d(filtered_x, filtered_data[:, col].astype(float), kind='linear', bounds_error=False, fill_value=np.nan)
        interpolated_data[:, col] = f(x_new)
    if not regird:
        interpolated_data[interpolated_data[:, -1] < 1 - 1e-8, -1] = 0.
    return interpolated_data, len(filtered_indices), len(x_original)

def process_flamelet(dir, control_variables_name, control_variables_coefficient, control_variables_constant, flame_type, gas,
                     prod_and_cons_indices, source_term_indices, H_adiabatic):
    
    f = initialize_flame(flame_type, gas)
    f.restore(dir)
    cv_data = []

    for name, coefficient, const in zip(control_variables_name, control_variables_coefficient, control_variables_constant):
        if np.all(coefficient == 0):
            if name == 'He':
                H_ref = f.enthalpy_mass[0]
                He_data = np.array([H_ref for _ in range(len(f.grid))])
                cv_data.append(He_data[:, np.newaxis])
        else:
            control_variables_calculated = np.dot(coefficient, f.Y).T + const
            cv_data.append(control_variables_calculated[:, np.newaxis])

    Y = f.Y.T
    h = f.enthalpy_mass[:, np.newaxis]
    fu = cv_data[control_variables_name.index('Z')]
    if 'Z2' in control_variables_name:
        di = cv_data[control_variables_name.index('Z2')]

    if 'He' in control_variables_name:
        He_index = control_variables_name.index('He')
        if 'Z2' not in control_variables_name:
            cv_data[He_index] -= (H_adiabatic[1] - H_adiabatic[0]) * fu[0] + H_adiabatic[0]
        else:
            cv_data[He_index] -= H_adiabatic[0] * di[0] + H_adiabatic[1] * fu[0] + H_adiabatic[2] * (1. - di[0] - fu[0])

    # if 'Z2' in control_variables_name:
    #     cv_data[control_variables_name.index('PV')] -= cv_data[control_variables_name.index('Z2')] + cv_data[control_variables_name.index('Z')] * 0.077288877
    # if 'Z2' in control_variables_name:
        # di_min = np.min(di) if hasattr(di, '__array__') or isinstance(di, (list, tuple)) else di
        # if di_min > 0.99:
        #     cv_data[control_variables_name.index('Z')] = [[_] for _ in np.linspace(1, 0, len(di))] ###np.linspace(1, 0, len(di))  
        # else:
        #     cv_data[control_variables_name.index('Z')] = np.clip(fu / (1.0 - di + 1e-20), 0.0, 1.0)

    HRR = f.heat_release_rate[:, np.newaxis]

    molecular_weight = f.gas.molecular_weights

    source_mass = f.net_production_rates[source_term_indices] * molecular_weight[source_term_indices][:, np.newaxis] \
        if len(source_term_indices) > 0 else np.array([])
    creation_mass = f.creation_rates[prod_and_cons_indices] * molecular_weight[prod_and_cons_indices][:, np.newaxis] \
        if len(prod_and_cons_indices) > 0 else np.array([])
    destruction_mass = f.destruction_rates[prod_and_cons_indices] * molecular_weight[prod_and_cons_indices][:, np.newaxis] \
        if len(prod_and_cons_indices) > 0 else np.array([])

    pv_coefficients = control_variables_coefficient[control_variables_name.index("PV")]
    grid_len = f.T.shape[0]

    source_pv = np.zeros(grid_len)  
    for i in range(f.gas.n_species):
        source_pv += pv_coefficients[i] * f.net_production_rates[i] * molecular_weight[i]

    source_pv = source_pv[:, np.newaxis]
    if np.max(f.T) < 1000:
        flamelet_data = np.zeros((f.Y.shape[1], 1))
    else:
        flamelet_data = np.ones((f.Y.shape[1], 1))
    arrays_to_stack = []
    for arr in cv_data:
        arrays_to_stack.append(arr)

    for arr in [source_mass.T, creation_mass.T, destruction_mass.T, source_pv, HRR, h, Y, flamelet_data]:
        if arr.size != 0:
            arrays_to_stack.append(arr)

    return np.hstack(arrays_to_stack)

def interpolate_nd_InferFlametable(path, level, gridPoints, control_variables_name,
     control_variables_coefficient, control_variables_constant, f, gas, prod_and_cons_indices, source_term_indices, H_adiabatic, control_settings):
    if level == len(gridPoints) - 1:
        data = process_flamelet(path, control_variables_name, control_variables_coefficient, control_variables_constant,
                                 f, gas, prod_and_cons_indices, source_term_indices, H_adiabatic)
        data_, len_filtered_indices, len_x_original = \
            filter_and_interpolate(level, np.array(gridPoints[level]).squeeze(), data, False, control_settings[level])
        print(f"Interpolating in the path {path}, {len_filtered_indices} of {len_x_original} are used")
        return data_
    
    entries = os.listdir(path)
    sub_paths = sorted(os.path.join(path, entry) for entry in entries if os.path.isdir(os.path.join(path, entry)) or (entry.endswith('.h5') and os.path.isfile(os.path.join(path, entry))))
    
    if level == len(gridPoints) - 2:
        with Pool(cpu_count()) as pool:
            original_data = np.array(
                pool.starmap(interpolate_nd_InferFlametable,[(d, level+1, gridPoints, control_variables_name,
                        control_variables_coefficient, control_variables_constant, f, 
                        gas, prod_and_cons_indices, source_term_indices, H_adiabatic, control_settings)
                        for d in sub_paths
                    ]
                )
            )
    else:
        original_data = np.array([interpolate_nd_InferFlametable(d, level + 1, gridPoints, control_variables_name, control_variables_coefficient,
              control_variables_constant,f, gas, prod_and_cons_indices, source_term_indices, H_adiabatic, control_settings) for d in sub_paths])
    
    interpolated_data_shape = [len(gridPoints[level])] + list(np.shape(original_data)[1:])
    interpolated_data = np.empty(interpolated_data_shape)
    
    middle_dims = np.shape(original_data)[1:-1]
    for idx in np.ndindex(*middle_dims):
        slices = [slice(None)] + [slice(i, i + 1) for i in idx] + [slice(None)]
        squeezed_original_data = original_data[tuple(slices)].squeeze()
        data, len_filtered_indices, len_x_original = \
            filter_and_interpolate(level, np.array(gridPoints[level]).squeeze(), squeezed_original_data, False, control_settings[level])
        print(f"Interpolating in the path {path} and indices: {idx}, {len_filtered_indices} of {len_x_original} are used") 
        interpolated_data[tuple(slices)] = data.reshape(interpolated_data[tuple(slices)].shape)
    return interpolated_data