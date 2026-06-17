#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import matplotlib.pyplot as plt
import numpy as np
import os
import shutil
import tomli
import sys

from SRC.read_binary_data import *
from SRC.read_config import *

def load_slice_dims_from_config(config_path):
    """dimension"""
    try:
        with open(config_path, 'rb') as f:
            config = tomli.load(f)
        
        slice_dims_config = config.get('interpolate_slice_dims', {})
        
        slice_dims = {}
        for key, value in slice_dims_config.items():
            try:
                int_key = int(key)
                slice_dims[int_key] = int(value)
            except (ValueError, TypeError):
                print(f"Warning: dimension: {key}={value},skipped")
                continue
        
        return slice_dims
    except Exception as e:
        print(f"Error: {e}")
        return {}

def plot_InferFlame_contours(InferFlame_data, InferFlame_variable_names, slice_dims, plot_dir_path):
    all_dims = set(range(len(InferFlame_data.shape) - 1))  
    sliced_dims = set(slice_dims.keys())
    plotable_dims = sorted(list(all_dims - sliced_dims))  
    
    if len(plotable_dims) < 2:
        raise ValueError(
            f"Need at least 2 free dimensions for plotting, but only {len(plotable_dims)} available. "
            f"Slice dims: {slice_dims}, Data shape: {InferFlame_data.shape[:-1]}"
        )
    
    x_dim, y_dim = plotable_dims[0], plotable_dims[1]
    
    font_family = plt.rcParams['font.family']
    font_size = plt.rcParams['font.size']
    font_style = plt.rcParams['font.style']
    
    for plot_name in InferFlame_variable_names:
        plot_index = np.where(np.array(InferFlame_variable_names) == plot_name)[0][0]
        
        slices = [slice(None)] * (len(InferFlame_data.shape) - 1)
        
        for dim, idx in slice_dims.items():
            slices[dim] = idx
        
        x = InferFlame_data[tuple(slices + [x_dim])]
        y = InferFlame_data[tuple(slices + [y_dim])]
        z = InferFlame_data[tuple(slices + [plot_index])]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        contour = ax.contourf(x, y, z, levels=150, cmap='turbo')
        cbar = plt.colorbar(contour, ax=ax)
        
        cbar.ax.tick_params(labelsize=font_size)
        
        x_var_name = InferFlame_variable_names[x_dim]
        y_var_name = InferFlame_variable_names[y_dim]
        
        ax.set_xlabel(x_var_name, fontfamily=font_family, fontsize=font_size, fontstyle=font_style)
        ax.set_ylabel(y_var_name, fontfamily=font_family, fontsize=font_size, fontstyle=font_style)
        ax.set_title(f'{plot_name} ', fontfamily=font_family, fontsize=font_size, fontstyle=font_style)
        
        ax.tick_params(axis='both', which='major', labelsize=font_size)
        
        save_path = os.path.join(plot_dir_path, f'{plot_name}.png')
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

if __name__ == "__main__":
    config_path = get_config_path()
    print(f"{config_path}")
    
    with open(config_path, "rb") as f:
        config = tomli.load(f)
    
    flame_type = config["sim"]["flame_type"]
    save_path_root = build_save_path(config, flame_type)
    output_dir = save_path_root + "Tab_Re"
    
    print(f"{output_dir}")
    
    bin_path = os.path.join(output_dir, 'database')
    
    if not os.path.exists(bin_path):
        print(f"Error: file does not exist: {bin_path}")
        sys.exit(1)
    
    data_dict = read_binary_fg_data(bin_path)
    
    InferFlame_data = data_dict['InferFlame_data']
    grid_points = data_dict['grid_points']
    InferFlame_variable_names = data_dict['InferFlame_variable_names']
    # ======================================================
    
    slice_dims = load_slice_dims_from_config(config_path)
    print(f"dimension: {slice_dims}")
    
    plot_dir_path = os.path.join(output_dir, 'contour_plots')
    
    if os.path.exists(plot_dir_path):
        shutil.rmtree(plot_dir_path)
        print(f"{plot_dir_path}")
    
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 25
    plt.rcParams['font.style'] = 'normal'
    
    os.makedirs(plot_dir_path, exist_ok=True)
    print(f"{plot_dir_path}")
    
    plot_InferFlame_contours(InferFlame_data, InferFlame_variable_names, slice_dims, plot_dir_path)
    print(f"Plots saved: {plot_dir_path}")
