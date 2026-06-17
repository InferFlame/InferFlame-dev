#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import cantera as ct

def calculate_methane_air_mixture(phi, temperature=300, pressure=ct.one_atm):
    """-phi: (Φ)
        temperature: (K), 300K
        pressure: (Pa), 1
    
    """
    fuel = ct.Solution('gri30.yaml')
    oxidizer = ct.Solution('gri30.yaml')
    
    # fuel.TPX = temperature, pressure, 'CH4:1'
    # oxidizer.TPX = temperature, pressure, 'N2:3.76, O2:1'

    fuel.TPY = temperature, pressure, 'CH4:1'
    oxidizer.TPY = temperature, pressure, 'N2:0.767, O2:0.233'
    
    gas = ct.Solution('gri30.yaml')
    
    gas.set_equivalence_ratio(phi, fuel.X, oxidizer.X)
    gas.TP = temperature, pressure
    
    species_list = gas.species_names
    mole_fractions = gas.X
    mass_fractions = gas.Y
    
    gas_adiabatic = ct.Solution('gri30.yaml')
    gas_adiabatic.set_equivalence_ratio(phi, fuel.X, oxidizer.X)
    gas_adiabatic.TP = temperature, pressure
    gas_adiabatic.equilibrate('HP')
    adiabatic_temp = gas_adiabatic.T
    
    primary_species = ['CH4', 'O2', 'N2', 'CO2', 'H2O', 'Ar']
    results = {}
    
    for i, species in enumerate(species_list):
        if species in primary_species or mole_fractions[i] > 0.00001:
            results[species] = {
                'mole_fraction': mole_fractions[i],
                'mass_fraction': mass_fractions[i]
            }
    
    fuel_species = {}
    oxidizer_species = {}
    
    for i, species in enumerate(fuel.species_names):
        if fuel.X[i] > 1e-6:
            fuel_species[species] = {
                'mole_fraction': fuel.X[i],
                'mass_fraction': fuel.Y[i]
            }
    
    for i, species in enumerate(oxidizer.species_names):
        if oxidizer.X[i] > 1e-6:
            oxidizer_species[species] = {
                'mole_fraction': oxidizer.X[i],
                'mass_fraction': oxidizer.Y[i]
            }
    
    return {
        'initial_temperature': temperature,
        'pressure': pressure,
        'adiabatic_flame_temp': adiabatic_temp,
        'mixture_components': results,
        'fuel_components': fuel_species,
        'oxidizer_components': oxidizer_species
    }

def format_composition(components):
    """info"""
    sorted_species = sorted(components.items(), 
                          key=lambda x: x[1]['mole_fraction'], 
                          reverse=True)
    
    mole_str = ", ".join([f"{species}:{data['mole_fraction']:.6f}" 
                        for species, data in sorted_species 
                        if data['mole_fraction'] > 1e-6])
    
    mass_str = ", ".join([f"{species}:{data['mass_fraction']:.6f}" 
                        for species, data in sorted_species 
                        if data['mole_fraction'] > 1e-6])
    
    return mole_str, mass_str

if __name__ == "__main__":
    phi = float(input("Equivalence ratio (phi): "))
    results = calculate_methane_air_mixture(phi)
    
    print("\nThermodynamic state:")
    print(f"{results['initial_temperature']} K")
    print(f"{results['pressure']/ct.one_atm:.2f} atm")
    print(f"{results['adiabatic_flame_temp']:.2f} K")
    
    print("\nFuel composition:")
    fuel_mole, fuel_mass = format_composition(results['fuel_components'])
    print("Mole fractions:", fuel_mole)
    print("Mass fractions:", fuel_mass)
    
    print("\nOxidizer composition:")
    ox_mole, ox_mass = format_composition(results['oxidizer_components'])
    print("Mole fractions:", ox_mole)
    print("Mass fractions:", ox_mass)
    
    print("\nMixture composition:")
    mix_mole, mix_mass = format_composition(results['mixture_components'])
    print("Mole fractions:", mix_mole)
    print("Mass fractions:", mix_mass)
