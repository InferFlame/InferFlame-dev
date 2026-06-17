#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import cantera as ct
import numpy as np

def calculate_mass_fraction_matrix(mechanism_file):
    gas = ct.Solution(mechanism_file)
    n = gas.n_species
    m = gas.n_elements
    element_names = gas.element_names
    element_weights = gas.atomic_weights
    mass_fraction_matrix = np.zeros((n, m))
    for i, species in enumerate(gas.species()):
        composition = species.composition
        molecular_weight = species.molecular_weight
        for j, element in enumerate(element_names):
            if element in composition:
                mass_fraction_matrix[i, j] = (composition[element] * element_weights[j]) / molecular_weight
            else:
                mass_fraction_matrix[i, j] = 0.0
    return mass_fraction_matrix.T

def bilger_coefficients(mechanism_file, fuel_gas, oxidizer_gas):
    gas = ct.Solution(mechanism_file)
    element_names = gas.element_names
    atomic_weights = gas.atomic_weights
    beta_coefficients = {'C': 2.0, 'H': 0.5, 'O': -1.0}
    element_coefficients = {element: 0.0 for element in element_names}
    for element, coeff in beta_coefficients.items():
        if element in element_names:
            element_coefficients[element] = coeff / atomic_weights[element_names.index(element)]
    def calculate_beta(gas):
        beta = 0.0
        for element, coeff in element_coefficients.items():
            Y_element = gas.elemental_mass_fraction(element)
            beta += coeff * Y_element
        return beta
    beta_fuel = calculate_beta(fuel_gas)
    beta_ox = calculate_beta(oxidizer_gas)
    denominator = beta_fuel - beta_ox
    z_coefficients = np.array([element_coefficients[element] / denominator for element in element_names])
    a_const = -beta_ox / denominator
    # z_coefficients += a_const
    return z_coefficients, a_const

def mixture_fraction_coeff(mechanism_file, fuel_gas, oxidizer_gas):
    coeff, const = bilger_coefficients(mechanism_file, fuel_gas, oxidizer_gas)
    coeff = coeff[np.newaxis, :] @ calculate_mass_fraction_matrix(mechanism_file)
    coeff = coeff.squeeze()
    return coeff, const
