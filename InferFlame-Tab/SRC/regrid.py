#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

from interpolate import *
import numpy as np

def Z_H_regrid(InferFlame_data, grid_points):
    cv_size = np.array([len(_) for _ in grid_points])
    for i in range(cv_size[2]):
        data2d = InferFlame_data[:, :, i, :].copy()
        Z_min = InferFlame_data[0, :, i, 0]
        index = np.argmax(Z_min < min(Z_min) + 2e-7)
        interpolated_rows = [
            filter_and_interpolate(0, grid_points[0].squeeze(),
                                np.concatenate([
                                    np.flip(data2d[0, j:index+1, :], axis=0),
                                    data2d[:, j, :], data2d[-1, j:index+1, :]
                                ], axis=0) if j < index else data2d[:, j, :],
                                True)[0]
            for j in range(cv_size[1])
        ]
        data2d = np.stack(interpolated_rows, axis=1)
        interpolated_cols = [
            filter_and_interpolate(1, grid_points[1].squeeze(), data2d[j, :, :], True)[0]
            for j in range(cv_size[0])
        ]
        InferFlame_data[:, :, i, :] = np.stack(interpolated_cols, axis=0)
    for i in range(cv_size[0]):
        for j in range(cv_size[1]):
            InferFlame_data[i, j, :, :] = \
                filter_and_interpolate(2, grid_points[2].squeeze(), InferFlame_data[i, j, :, :], True)[0]
    return InferFlame_data
 
def extrapolate_H(InferFlame_data, grid_points, H_min, He_index):
    cv_size = np.array([len(_) for _ in grid_points])
    for i in range(cv_size[0]):
        for j in range(cv_size[2]):
            extrapolated_data = InferFlame_data[i, 0, j, :].squeeze().copy()
            extrapolated_data[He_index] -= 5000
            extrapolated_data[1] = H_min
            extrapolated_data = extrapolated_data[np.newaxis, :]
            InferFlame_data_2d = InferFlame_data[i, :, j, :].squeeze()
            data_new = np.concatenate([extrapolated_data, InferFlame_data_2d])
            InferFlame_data[i, :, j, :] = \
                filter_and_interpolate(1, grid_points[1].squeeze(), data_new, True)[0]
    return InferFlame_data

def regrid_PV(InferFlame_data, grid_points, dim_num):
    middle_dims = np.shape(InferFlame_data)[:dim_num]
    for idx in np.ndindex(*middle_dims):
        slices = [slice(i, i + 1) for i in idx] + [slice(None)] + [slice(None)]
        squeezed_original_data = InferFlame_data[tuple(slices)].squeeze()
        data = filter_and_interpolate(dim_num, np.array(grid_points[dim_num]).squeeze(), squeezed_original_data, True)[0] 
        InferFlame_data[tuple(slices)] = data.reshape(InferFlame_data[tuple(slices)].shape)
    return InferFlame_data

def H_Z2_regrid(InferFlame_data, grid_points):
    cv_size = np.array([len(_) for _ in grid_points])
    
    # Process the first three dimensions similar to original, but preserving the last two dimensions
    for i in range(cv_size[2]):  # Loop through dimension c
        for k in range(InferFlame_data.shape[3]):  # Loop through new dimension d
                # Extract 2D slice (a,b) for fixed c,d,e
            data2d = InferFlame_data[:, :, i, k, :].copy()
            
            # Interpolate rows (dimension b)
            interpolated_rows = [
                filter_and_interpolate(0, grid_points[0].squeeze(),
                np.concatenate([
                    data2d[0, :j, :],
                    data2d[:, j, :]
                ], axis=0),
                True)[0]
                for j in range(cv_size[1])
            ]

            data2d = np.stack(interpolated_rows, axis=1)
            
            # Interpolate columns (dimension a)
            interpolated_cols = [
                filter_and_interpolate(1, grid_points[1].squeeze(), data2d[j, :, :], True)[0]
                for j in range(cv_size[0])
            ]
            InferFlame_data[:, :, i, k, :] = np.stack(interpolated_cols, axis=0)
    
    return InferFlame_data
