#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import cantera as ct
import numpy as np

def parse_composition_string(comp_str):
    """Parse a composition string into a dictionary.
    
    Args:
        comp_str: String in format "CH4:0.4, H2:0.6" or similar
        
    Returns:
        Dictionary of species: mole fractions
    """
    comp = {}
    for item in comp_str.split(','):
        item = item.strip()
        if not item:
            continue
        species, value = item.split(':')
        comp[species.strip()] = float(value.strip())
    return comp

def compute_alpha_matrix(mech_file, stream0_str, stream1_str, stream2_str, input_type='mole'):
    """Compute the alpha matrix and stream species mass fractions.
    
    Args:
        mech_file: Path to the mechanism file
        stream0_str: Composition string for stream0 (e.g., "CH4:0.4, H2:0.6")
        stream1_str: Composition string for stream1 
        stream2_str: Composition string for stream2
        input_type: 'mole' or 'mass' for input composition type
        
    Returns:
        alpha: The transformation matrix (3×Ns)
        species_names: List of species names
        stream_mass_fracs: List of mass fraction dicts for each stream
        all_species: List of all species objects
    """
    # Parse input strings into dictionaries
    stream0 = parse_composition_string(stream0_str)
    stream1 = parse_composition_string(stream1_str)
    stream2 = parse_composition_string(stream2_str)
    
    # Initialize Cantera solution
    gas = ct.Solution(mech_file)
    all_species = gas.species()
    species_names = [s.name for s in all_species]
    
    # Get elements and atomic weights
    elements = list({e for s in all_species for e in s.composition.keys()})
    aw = {e: ct.Element(e).weight for e in elements}
    
    # Process streams
    streams = [stream0, stream1, stream2]
    stream_matrix = np.zeros((len(elements), 3))
    stream_mass_fracs = []
    
    for i, comp in enumerate(streams):
        # Normalize composition
        total = sum(comp.values())
        norm_comp = {k: v/total for k, v in comp.items()}
        
        # Convert to mass fractions if needed
        if input_type == 'mole':
            mw_mix = sum(gas.species(k).molecular_weight * v for k, v in norm_comp.items())
            mass_fracs = {k: v*gas.species(k).molecular_weight/mw_mix for k, v in norm_comp.items()}
        else:
            mass_fracs = norm_comp
        
        stream_mass_fracs.append(mass_fracs)
        
        # Calculate element mass fractions
        for e_idx, elem in enumerate(elements):
            stream_matrix[e_idx, i] = sum(
                mf * sum(aw[e]*n for e, n in gas.species(k).composition.items() if e == elem)/gas.species(k).molecular_weight
                for k, mf in mass_fracs.items()
            )
    
    # Create species matrix
    species_matrix = np.zeros((len(elements), len(all_species)))
    for s_idx, spec in enumerate(all_species):
        for e_idx, elem in enumerate(elements):
            if elem in spec.composition:
                species_matrix[e_idx, s_idx] = aw[elem] * spec.composition[elem] / spec.molecular_weight
    
    # Compute alpha matrix
    alpha = np.linalg.pinv(stream_matrix) @ species_matrix
    return alpha, species_names, stream_mass_fracs, all_species

def create_stream_species_matrix(all_species, stream_mass_fracs):
    """Create the Ns×3 matrix of species mass fractions."""
    mat = np.zeros((len(all_species), 3))
    for i in range(3):
        for s_idx, spec in enumerate(all_species):
            if spec.name in stream_mass_fracs[i]:
                mat[s_idx, i] = stream_mass_fracs[i][spec.name]
    return mat

if __name__ == "__main__":
    # Example usage with test
    alpha, species_names, stream_mass_fracs, all_species = compute_alpha_matrix(
        'gri30.yaml',
        stream0_str="O2:1.0",
        stream1_str="CH4:0.6, H2:0.4",
        stream2_str="H2O:1.0",
        input_type='mole'
    )
    
    # Create stream species matrix
    stream_species_mat = create_stream_species_matrix(all_species, stream_mass_fracs)
    
    # Compute and print results
    result = alpha @ stream_species_mat
    
    print("\nAlpha matrix (3×{}):".format(len(species_names)))
    print(np.round(alpha, 4))
    
    print("\nStream species mass fraction matrix ({}×3):".format(len(species_names)))
    print(np.round(stream_species_mat, 4))
    
    print("\nVerification result (should be identity matrix):")
    print(np.round(result, 4))