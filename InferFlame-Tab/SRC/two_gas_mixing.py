#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import cantera as ct

def adiabatic_mixing(gas1, gas2, n1, n2, mech):
    gas = ct.Solution(mech)
    total_mass_fraction = n1 + n2
    Y_mix = (n1 * gas1.Y + n2 * gas2.Y) / total_mass_fraction
    h_mix = (n1 * gas1.enthalpy_mass + n2 * gas2.enthalpy_mass) / total_mass_fraction 
    gas.HPY = h_mix, gas1.P, Y_mix  
    return gas

def calculate_mixture_fraction(fuel, oxidizer,mechanism, phi):
    fuel_comp = {sp: fuel.X[i] for i, sp in enumerate(fuel.species_names)}
    oxidizer_comp = {sp: oxidizer.X[i] for i, sp in enumerate(oxidizer.species_names)}
    mixture = ct.Solution(mechanism)
    mixture.set_equivalence_ratio(phi, fuel_comp, oxidizer_comp)
    return mixture.mixture_fraction(fuel_comp, oxidizer_comp)