#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import sys
import os
import tomli
import subprocess
from SRC.read_config import *

def main():

    config_path = get_config_path()
    
    print(f"{config_path}")
    
    config = load_toml_config(config_path)
    
    adiabatic_enabled = config['sim'].get('adiabatic', False)
    three_stream_enabled = config['sim'].get('three_stream_enabled', False)
    
    print(f"adiabatic_enabled = {adiabatic_enabled}")
    print(f"three_stream_enabled = {three_stream_enabled}")
    
    if adiabatic_enabled:
        print("Running adiabatic two-stream flamelet solver")
        run_script_in_subprocess("adiabatic_2streams_flame.py")
    else:
        if three_stream_enabled:
            print("Running non-adiabatic three-stream flamelet solver")
            run_script_in_subprocess("non_adiabatic_3streams_flame.py")
        else:
            print("Running non-adiabatic two-stream flamelet solver")
            run_script_in_subprocess("non_adiabatic_2streams_flame.py")

if __name__ == "__main__":
    main()
