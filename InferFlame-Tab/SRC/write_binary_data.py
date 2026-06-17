#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import numpy as np
import struct
import os
import sys

def write_array(f, array):
    """info(double)"""
    f.write(struct.pack('>i', len(array)))
    if len(array) > 0:
        array_bytes = array.astype('>f8').tobytes()
        f.write(array_bytes)

def write_string_array(f, string_list):
    """info"""
    f.write(struct.pack('>i', len(string_list)))
    for s in string_list:
        s_bytes = s.encode('utf-8')
        f.write(struct.pack('>i', len(s_bytes)))
        f.write(s_bytes)

def write_binary_fg_data(npz_path, bin_path):
    """NPZ,binary"""
    print(f"\n========== ==========")
    print(f"{npz_path}")
    print(f"{bin_path}")
    print(f"Python byte order: {sys.byteorder}")

    data = np.load(npz_path, allow_pickle=True)
    InferFlame_data = data['InferFlame_data']  
    grid_points = data['grid_points'] 
    InferFlame_variable_names = data['InferFlame_variable_names'] 
    cv_size = len(grid_points)
    
    print(f"\n:")
    print(f"  InferFlame_data shape: {InferFlame_data.shape}")
    print(f"  control variable dimension count: {cv_size}")
    
    cv_min = []
    cv_max = []
    
    control_vars_data = InferFlame_data[..., :cv_size]
    
    for i in range(cv_size):
        slices = [slice(None)] * (i + 1) + [slice(0, 1)] * (cv_size - i - 1) + [i]
        
        extracted = control_vars_data[tuple(slices)].squeeze()
        
        min_val = np.min(extracted, axis=-1)
        max_val = np.max(extracted, axis=-1)
        
        cv_min.append(min_val)
        cv_max.append(max_val)
    
    if isinstance(grid_points, np.ndarray):
        grid_points = [grid_points[i] for i in range(cv_size)]
    
    with open(bin_path, 'wb') as f:
        f.write(struct.pack('>i', cv_size))
        
        grid_dimensions = InferFlame_data.shape[:-1]
        for dim_size in grid_dimensions:
            f.write(struct.pack('>i', dim_size))
        
        write_string_array(f, InferFlame_variable_names)
        
        for dim in range(cv_size):
            grid_points_array = grid_points[dim].flatten()
            write_array(f, grid_points_array)
            
            min_values_array = cv_min[dim].flatten()
            write_array(f, min_values_array)
            
            max_values_array = cv_max[dim].flatten()
            write_array(f, max_values_array)
        
        interpolation_data = InferFlame_data[..., cv_size:].flatten()
        write_array(f, interpolation_data)
    
    file_size = os.path.getsize(bin_path)
    print(f"\n!")
    print(f"  {file_size:,} bytes")
    
    return bin_path