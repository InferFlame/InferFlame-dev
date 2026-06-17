#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import numpy as np
import struct

def read_binary_fg_data(bin_path):
    """
    InferFlame,cv_mincv_maxvariables
    
    dict: - InferFlame_data: (dimension..., variables)
            - grid_points: dimension
            - InferFlame_variable_names: variables
            - cv_size: control variable dimension count
            - original_shape: """
    
    def read_array(f):
        """info(double)"""
        length_bytes = f.read(4)
        if not length_bytes or len(length_bytes) < 4:
            return None
        length = struct.unpack('>i', length_bytes)[0]
        if length == 0:
            return np.array([], dtype=np.float64)
        array_bytes = f.read(length * 8)
        if len(array_bytes) < length * 8:
            raise ValueError(f"{length*8} bytes,{len(array_bytes)} bytes")
        array = np.frombuffer(array_bytes, dtype='>f8').astype(np.float64)
        return array
    
    def read_string_array(f):
        """info"""
        length_bytes = f.read(4)
        if not length_bytes or len(length_bytes) < 4:
            return None
        length = struct.unpack('>i', length_bytes)[0]
        string_list = []
        for _ in range(length):
            str_len_bytes = f.read(4)
            if not str_len_bytes or len(str_len_bytes) < 4:
                raise ValueError("Incomplete string length field")
            str_len = struct.unpack('>i', str_len_bytes)[0]
            s_bytes = f.read(str_len)
            if len(s_bytes) < str_len:
                raise ValueError(f"{str_len} bytes,{len(s_bytes)} bytes")
            string_list.append(s_bytes.decode('utf-8'))
        return string_list
    
    print(f"\n========== ==========")
    print(f"File path: {bin_path}")
    
    with open(bin_path, 'rb') as f:
        cv_size_bytes = f.read(4)
        if not cv_size_bytes:
            raise ValueError("Missing control variable dimension count")
        cv_size = struct.unpack('>i', cv_size_bytes)[0]
        print(f"control variable dimension count: {cv_size}")
        
        grid_dimensions = []
        for dim_idx in range(cv_size):
            dim_bytes = f.read(4)
            if not dim_bytes:
                raise ValueError(f"dimension {dim_idx} grid point count")
            dim = struct.unpack('>i', dim_bytes)[0]
            grid_dimensions.append(dim)
        print(f"dimension: {grid_dimensions}")
        
        InferFlame_variable_names = read_string_array(f)
        if InferFlame_variable_names is None:
            raise ValueError("variables")
        
        total_vars = len(InferFlame_variable_names)
        state_vars = total_vars - cv_size
        print(f"variables: {total_vars} (variables: {cv_size}, variables: {state_vars})")
        print(f"variables: {InferFlame_variable_names}")
        
        grid_points = []
        cv_min = []
        cv_max = []
        
        for dim in range(cv_size):
            grid_array = read_array(f)
            if grid_array is None:
                raise ValueError(f"dimension {dim}")
            grid_points.append(grid_array)
            
            min_array = read_array(f)
            if min_array is None:
                raise ValueError(f"dimension {dim} min")
            cv_min.append(min_array)
            
            max_array = read_array(f)
            if max_array is None:
                raise ValueError(f"dimension {dim} max")
            cv_max.append(max_array)
        
        interpolation_data = read_array(f)
        if interpolation_data is None:
            raise ValueError("Reading interpolation data")
        
        total_grid_points = np.prod(grid_dimensions)
        print(f"grid point count: {total_grid_points:,}")
        
        expected_interp_size = total_grid_points * state_vars
        if len(interpolation_data) != expected_interp_size:
            raise ValueError(f"{expected_interp_size}, {len(interpolation_data)}")
        
        interp_shape = tuple(grid_dimensions) + (state_vars,)
        interp_data_reshaped = interpolation_data.reshape(interp_shape)
        
        InferFlame_shape = tuple(grid_dimensions) + (total_vars,)
        InferFlame_data = np.zeros(InferFlame_shape, dtype=np.float64)
        
        print(f"\nReconstructing control variable fields...")
        
        for dim in range(cv_size):
            print(f"  dimension {dim}...")
            
            grid_vals = grid_points[dim]
            
            grid_min = np.min(grid_vals)
            grid_max = np.max(grid_vals)
            if abs(grid_max - grid_min) < 1e-12:
                normalized_grid = np.ones_like(grid_vals) * 0.5
            else:
                normalized_grid = (grid_vals - grid_min) / (grid_max - grid_min)
            
            min_vals = cv_min[dim]
            max_vals = cv_max[dim]
            
            if dim == 0:
                cv_values = min_vals[0] + (max_vals[0] - min_vals[0]) * normalized_grid
                
                expand_shape = (grid_dimensions[0],) + (1,) * (cv_size - 1)
                cv_values_expanded = cv_values.reshape(expand_shape)
                InferFlame_data[..., 0] = cv_values_expanded
                
            else:
                prev_shape = tuple(grid_dimensions[:dim])
                
                min_reshaped = min_vals.reshape(prev_shape)
                max_reshaped = max_vals.reshape(prev_shape)
                
                broadcast_shape = prev_shape + (1,) * (cv_size - dim)
                min_broadcast = min_reshaped.reshape(broadcast_shape)
                max_broadcast = max_reshaped.reshape(broadcast_shape)
                
                norm_shape = (1,) * dim + (grid_dimensions[dim],) + (1,) * (cv_size - dim - 1)
                norm_broadcast = normalized_grid.reshape(norm_shape)
                
                cv_values = min_broadcast + (max_broadcast - min_broadcast) * norm_broadcast
                InferFlame_data[..., dim] = cv_values
        
        InferFlame_data[..., cv_size:] = interp_data_reshaped
        
        print(f"\nInferFlame data shape: {InferFlame_shape}")
        print("Binary data read completed")
        
        return {
            'InferFlame_data': InferFlame_data,
            'grid_points': grid_points,
            'InferFlame_variable_names': InferFlame_variable_names,
            'cv_size': cv_size,
            'original_shape': InferFlame_shape,
            'cv_min': cv_min,
            'cv_max': cv_max
        }


# ======================
# ======================
def test_read_binary_file():
    """info"""
    try:
        data = read_binary_fg_data('database')
        
        print("\n" + "="*50)
        print("")
        print("="*50)
        
        InferFlame_data = data['InferFlame_data']
        grid_points = data['grid_points']
        InferFlame_variable_names = data['InferFlame_variable_names']
        cv_size = data['cv_size']
        cv_min = data['cv_min']
        cv_max = data['cv_max']
        
        original_shape = data['original_shape']
        grid_dimensions = original_shape[:-1]
        
        print(f"InferFlame_data {InferFlame_data.shape}")
        print(f"dimension: {grid_dimensions}")
        print(f"variables: {len(InferFlame_variable_names)}")
        
        print(f"\nvariables:")
        for dim in range(cv_size):
            var_name = InferFlame_variable_names[dim]
            cv_data = InferFlame_data[..., dim]
            
            if dim == 0:
                if np.all(cv_data >= cv_min[0][0] - 1e-10) and np.all(cv_data <= cv_max[0][0] + 1e-10):
                    print(f"  Dimension{dim} ({var_name}): [{cv_min[0][0]:.4f}, {cv_max[0][0]:.4f}] ✓")
                else:
                    print(f"  Dimension{dim} ({var_name}):!")
            else:
                prev_shape = tuple(grid_dimensions[:dim])
                min_reshaped = cv_min[dim].reshape(prev_shape)
                max_reshaped = cv_max[dim].reshape(prev_shape)
                
                min_broadcast = np.expand_dims(min_reshaped, axis=tuple(range(dim, cv_size)))
                max_broadcast = np.expand_dims(max_reshaped, axis=tuple(range(dim, cv_size)))
                
                for i in range(dim, cv_size):
                    if i == dim:
                        continue
                    min_broadcast = np.repeat(min_broadcast, grid_dimensions[i], axis=i)
                    max_broadcast = np.repeat(max_broadcast, grid_dimensions[i], axis=i)
                
                if np.all(cv_data >= min_broadcast - 1e-10) and np.all(cv_data <= max_broadcast + 1e-10):
                    print(f"  Dimension{dim} ({var_name}): min/max ✓")
                else:
                    print(f"  Dimension{dim} ({var_name}):!")
        
        print(f"\n:")
        print(f"variables:")
        for dim in range(cv_size):
            var_name = InferFlame_variable_names[dim]
            min_val = np.min(InferFlame_data[..., dim])
            max_val = np.max(InferFlame_data[..., dim])
            print(f"  {var_name}: {min_val:.4f} {max_val:.4f}")
        
        if cv_size < len(InferFlame_variable_names):
            print(f"\nvariables (first 5):")
            for i in range(cv_size, min(cv_size + 5, len(InferFlame_variable_names))):
                var_name = InferFlame_variable_names[i]
                min_val = np.min(InferFlame_data[..., i])
                max_val = np.max(InferFlame_data[..., i])
                print(f"  {var_name}: {min_val:.4e} {max_val:.4e}")
        
        return data
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None


# ======================
# ======================
if __name__ == "__main__":
    data = test_read_binary_file()
    
    if data is not None:
        print("\n!")
        
        print("\n:")
        print("data = read_binary_fg_data('database')")
        print("InferFlame_data = data['InferFlame_data']")
        print("variable_names = data['InferFlame_variable_names']")
        print("cv_size = data['cv_size']")
