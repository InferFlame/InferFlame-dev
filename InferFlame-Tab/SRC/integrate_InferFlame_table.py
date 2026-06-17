#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import numpy as np
from scipy.stats import beta
from scipy.special import beta as beta_func

def integrate_InferFlame_data(InferFlame_data, grid_points, InferFlame_variable_names, index_to_integrate, num_of_xvar_dim):
    vargrid = np.linspace(0., 1., num_of_xvar_dim) ** 2

    w = beta_weights(grid_points[index_to_integrate], vargrid)

    original_shape = np.shape(InferFlame_data)[:-1]
    original_cv_size = len(grid_points)
    original_var_size = len(InferFlame_variable_names)
    conv_InferFlame_data = InferFlame_data.copy()
    conv_InferFlame_data = np.expand_dims(conv_InferFlame_data, axis=index_to_integrate + 1)
    conv_InferFlame_data = np.repeat(conv_InferFlame_data, num_of_xvar_dim, axis=index_to_integrate + 1)

    left_cv_size, right_cv_size = index_to_integrate, original_cv_size - index_to_integrate - 1
    # x = conv_InferFlame_data[..., index_to_integrate]
    # insert_data = x * (1. - x) * vargrid[(...,) + (np.newaxis,) * (right_cv_size)]
    insert_data = vargrid[(...,) + (np.newaxis,) * (right_cv_size)]
    conv_InferFlame_data = np.insert(conv_InferFlame_data, index_to_integrate + 1, insert_data, axis=-1)
    cv_dim = original_shape[:index_to_integrate] + original_shape[index_to_integrate + 1:]

    indices = np.meshgrid(*[np.arange(dim) for dim in cv_dim], indexing='ij')
    indices = [idx.ravel() for idx in indices]  

    original_slices = [slice(None)] * len(original_shape)
    new_slices = [slice(None)] * (len(original_shape) + 1)

    if original_cv_size == 1:
        for cv in range(index_to_integrate+1, original_var_size):
            data = w @ InferFlame_data[tuple(original_slices + [slice(cv, cv + 1)])].squeeze()
            data = data[left_cv_size * (np.newaxis,)  + (...,) + (right_cv_size + 1) * (np.newaxis,)]
            conv_InferFlame_data[tuple(new_slices + [slice(cv + 1, cv + 2)])] = data
    else:
        for idx in zip(*indices):
            original_slices[:index_to_integrate] = [slice(i, i + 1) for i in idx[:index_to_integrate]]
            original_slices[index_to_integrate + 1:] = [slice(i, i + 1) for i in idx[index_to_integrate:]]

            new_slices[:index_to_integrate] = [slice(i, i + 1) for i in idx[:index_to_integrate]]
            new_slices[index_to_integrate + 2:] = [slice(i, i + 1) for i in idx[index_to_integrate:]]

            for cv in range(index_to_integrate+1, original_var_size):
                data = w @ InferFlame_data[tuple(original_slices + [slice(cv, cv + 1)])].squeeze()
                data = data[left_cv_size * (np.newaxis,)  + (...,) + (right_cv_size + 1) * (np.newaxis,)]
                conv_InferFlame_data[tuple(new_slices + [slice(cv + 1, cv + 2)])] = data

            x = conv_InferFlame_data[tuple(new_slices + [slice(index_to_integrate, index_to_integrate + 1)])]
            varx = conv_InferFlame_data[tuple(new_slices + [slice(index_to_integrate + 1, index_to_integrate + 2)])]
            min_x, max_x = x.min(), x.max()
            varx *= (x - min_x) * (-x + max_x)

    varx_name = "var" + InferFlame_variable_names[index_to_integrate]
    conv_InferFlame_variable_names = np.insert(InferFlame_variable_names, index_to_integrate + 1, varx_name)

    return conv_InferFlame_data, vargrid, conv_InferFlame_variable_names

def beta_weights(grid, vargrid):
    nx = len(grid)
    nvar = len(vargrid)
    w = np.zeros((nx, nvar, nx))
    w[0, :, 0] = 1
    for i in range(1, nx - 1):
        mean = grid[i]
        w[i, 0, i] = 1
        for j in range(1, nvar - 1):
            gamma = 1 / (vargrid[j]) - 1
            a = mean * gamma
            b = (1 - mean) * gamma
            c0 = np.diff(beta.cdf(grid, a, b))
            c1 = np.diff(beta.cdf(grid, a + 1, b)) * beta_func(a + 1, b) / beta_func(a, b) / np.diff(grid)
            xm = (grid[:-1] + grid[1:]) / np.diff(grid) / 2
            w[i, j, :-1] = (0.5 + xm) * c0 - c1
            w[i, j, 1:] += (0.5 - xm) * c0 + c1
        w[i, -1, 0] = 1 - mean
        w[i, -1, -1] = mean
    w[-1, :, -1] = 1
    return w