#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import sys
import os
import tomli
import subprocess

def load_toml_config(config_path):
    """TOML"""
    with open(config_path, 'rb') as f:
        return tomli.load(f)

def run_script_in_subprocess(script_name):
    """Python"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(current_dir, script_name)
    
    if not os.path.exists(script_path):
        print(f"Error: {script_path}")
        sys.exit(1)
    
    cmd = [sys.executable, script_path]
    
    print(f"{' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True)
        print(f"{result.returncode}")
    except subprocess.CalledProcessError as e:
        print(f"Error: {e.returncode}")
        sys.exit(e.returncode)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

def get_config_path(config_loader_path="config_loader.toml"):
    """File path"""
    
    if not os.path.exists(config_loader_path):
        print(f"Warning: '{config_loader_path}' does not exist")
        return "config.toml"
    
    try:
        with open(config_loader_path, 'rb') as f:
            loader_config = tomli.load(f)
        
        config_path = loader_config.get('config_path', 'config.toml')
        
        if not os.path.exists(config_path):
            print(f"Error: file does not exist: {config_path}")
            sys.exit(1)
        
        return config_path
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

def build_save_path(config, flame_type, data_path=None):
    """_ad"""
    if "CounterflowDiffusionFlame" in flame_type:
        save_path_root = "Diff_"
    elif "FreeFlame" in flame_type:
        save_path_root = "Pre_"
    else:
        save_path_root = ""
    
    DD_enabled = config.get("compute_sim", {}).get("DD_enabled", False)
    if DD_enabled:
        save_path_root += "DD_"
    
    fuel_species = config['stream_species']['fuel']
    X_fu = fuel_species.replace(',', '_').replace(':', '_')
    save_path_root += "F_" + X_fu
    
    ox_species = config['stream_species']['oxidizer']
    X_ox = ox_species.replace(',', '_').replace(':', '_')
    save_path_root += "O_" + X_ox
    
    three_stream_enabled = config['sim']['three_stream_enabled']
    if three_stream_enabled and 'dilution' in config['stream_species']:
        di_species = config['stream_species']['dilution']
        X_di = di_species.replace(',', '_').replace(':', '_')
        save_path_root += "D_" + X_di

    adiabatic_enabled = config['sim'].get('adiabatic', False)
    if adiabatic_enabled:
        save_path_root += "_ad"

    if data_path:
        return os.path.join(data_path, save_path_root)
    else:
        return save_path_root

def get_save_path(config_path=None):
    """info"""
    
    if config_path is None:
        config_path = get_config_path()
    
    print(f"{config_path}")
    
    try:
        with open(config_path, "rb") as f:
            config = tomli.load(f)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    flame_type = config["sim"]["flame_type"]
    
    save_path_root = build_save_path(config, flame_type)
    
    output_dir = save_path_root + "Tab_Re"
    
    return {
        "config_path": config_path,
        "config": config,
        "flame_type": flame_type,
        "save_path_root": save_path_root,
        "output_dir": output_dir
    }

