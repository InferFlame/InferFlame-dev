#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import cantera as ct
import numpy as np

def hp_equilibrium(H_initial, P_initial, X_initial, mechanism_file='gri30.yaml'):
    gas = ct.Solution(mechanism_file)
    gas.HPX = H_initial, P_initial, X_initial
    gas.equilibrate('HP')
    return gas

def create_HPX(H_initial, P_initial, X_initial, mechanism_file='gri30.yaml'):
    gas = ct.Solution(mechanism_file)
    gas.HPX = H_initial, P_initial, X_initial
    return gas