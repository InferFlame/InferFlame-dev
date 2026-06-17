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
       
    print("InferFlame...")
    
    run_script_in_subprocess("create_InferFlame_table.py")

if __name__ == "__main__":
    main()