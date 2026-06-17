#==============================================
# InferFlame: All rights reserved.
# Xi'an Jiaotong University, AICombustionLab
# contact: wjzhang@xjtu.edu.cn
#================================================

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
import math
import time
from torch.cuda.amp import autocast
import gc
import os
from datetime import datetime, timedelta
import sys
import json

from SRC.read_binary_data import *
from SRC.read_config import *

# ======================
# ======================
TRAIN_SWITCH = {
    'train_special': True,
    'train_species': True,
    'train_other': True
}

EXCLUDED_VARIABLES = {
    'special': [],
    'species': [],
    'other': []
}

ALL_EXCLUDED_VARS = list(set(EXCLUDED_VARIABLES['special'] + 
                            EXCLUDED_VARIABLES['species'] + 
                            EXCLUDED_VARIABLES['other']))

RANDOM_SEED = 42

MODEL_CONFIG = {
    'min_lr': 5e-8,
}

SPECIAL_MODEL_ARCH = {
    'hidden_layers': [40, 40, 40, 40, 40],
    'activation': 'GELU',
    'num_epochs': 20,
    'excluded_vars': EXCLUDED_VARIABLES['special']
}

SPECIES_MODEL_ARCH = {
    'hidden_layers': [40, 40, 40, 40, 40],
    'activation': 'GELU',
    'num_epochs': 20,
    'excluded_vars': EXCLUDED_VARIABLES['species']
}

OTHER_MODEL_ARCH = {
    'hidden_layers': [40, 40, 40, 40],
    'activation': 'GELU',
    'num_epochs': 20,
    'excluded_vars': EXCLUDED_VARIABLES['other']
}

TRAINING_PARAMS = {
    'batch_size': 40000,
    'lr': 0.0002,
    'weight_decay': 0,
    'warmup_epochs': 10,
    'print_interval': 1,
    'num_workers': 32,
    'pin_memory': True,
    'use_amp': False,
}

CRITICAL_SPECIES_CONFIG = {
    'critical_radicals': ['OH'],
    'critical_pollutants': [],
    'critical_weight': 2,
    'normal_weight': 1.0,
}


def refresh_all_excluded_vars():
    """EXCLUDED_VARIABLES ALL_EXCLUDED_VARS"""
    ALL_EXCLUDED_VARS.clear()
    ALL_EXCLUDED_VARS.extend(
        set(EXCLUDED_VARIABLES['special'] + 
            EXCLUDED_VARIABLES['species'] + 
            EXCLUDED_VARIABLES['other'])
    )


def apply_training_config_from_toml(config):
    """TOML - training.batch_size
      - training.model_architecture.<special|species|other>.num_epochs
    """
    global TRAIN_SWITCH, EXCLUDED_VARIABLES, MODEL_CONFIG
    global SPECIAL_MODEL_ARCH, SPECIES_MODEL_ARCH, OTHER_MODEL_ARCH
    global TRAINING_PARAMS, CRITICAL_SPECIES_CONFIG

    training = config.get('training', {})
    if not training:
        return

    train_switch = training.get('train_switch', {})
    TRAIN_SWITCH.update({
        'train_special': train_switch.get('train_special', TRAIN_SWITCH['train_special']),
        'train_species': train_switch.get('train_species', TRAIN_SWITCH['train_species']),
        'train_other': train_switch.get('train_other', TRAIN_SWITCH['train_other']),
    })

    excluded = training.get('excluded_variables', {})
    EXCLUDED_VARIABLES['special'] = excluded.get('special', EXCLUDED_VARIABLES['special'])
    EXCLUDED_VARIABLES['species'] = excluded.get('species', EXCLUDED_VARIABLES['species'])
    EXCLUDED_VARIABLES['other'] = excluded.get('other', EXCLUDED_VARIABLES['other'])
    refresh_all_excluded_vars()

    TRAINING_PARAMS.update({
        'batch_size': training.get('batch_size', TRAINING_PARAMS['batch_size']),
        'lr': training.get('lr', TRAINING_PARAMS['lr']),
        'weight_decay': training.get('weight_decay', TRAINING_PARAMS['weight_decay']),
        'warmup_epochs': training.get('warmup_epochs', TRAINING_PARAMS['warmup_epochs']),
        'print_interval': training.get('print_interval', TRAINING_PARAMS['print_interval']),
        'num_workers': training.get('num_workers', TRAINING_PARAMS['num_workers']),
        'pin_memory': training.get('pin_memory', TRAINING_PARAMS['pin_memory']),
        'use_amp': training.get('use_amp', TRAINING_PARAMS['use_amp']),
    })

    MODEL_CONFIG['min_lr'] = training.get('min_lr', MODEL_CONFIG['min_lr'])

    model_arch = training.get('model_architecture', {})
    special_arch = model_arch.get('special', {})
    species_arch = model_arch.get('species', {})
    other_arch = model_arch.get('other', {})

    if special_arch:
        SPECIAL_MODEL_ARCH['hidden_layers'] = special_arch.get('hidden_layers', SPECIAL_MODEL_ARCH['hidden_layers'])
        SPECIAL_MODEL_ARCH['activation'] = special_arch.get('activation', SPECIAL_MODEL_ARCH['activation'])
        SPECIAL_MODEL_ARCH['num_epochs'] = special_arch.get('num_epochs', SPECIAL_MODEL_ARCH['num_epochs'])
    if species_arch:
        SPECIES_MODEL_ARCH['hidden_layers'] = species_arch.get('hidden_layers', SPECIES_MODEL_ARCH['hidden_layers'])
        SPECIES_MODEL_ARCH['activation'] = species_arch.get('activation', SPECIES_MODEL_ARCH['activation'])
        SPECIES_MODEL_ARCH['num_epochs'] = species_arch.get('num_epochs', SPECIES_MODEL_ARCH['num_epochs'])
    if other_arch:
        OTHER_MODEL_ARCH['hidden_layers'] = other_arch.get('hidden_layers', OTHER_MODEL_ARCH['hidden_layers'])
        OTHER_MODEL_ARCH['activation'] = other_arch.get('activation', OTHER_MODEL_ARCH['activation'])
        OTHER_MODEL_ARCH['num_epochs'] = other_arch.get('num_epochs', OTHER_MODEL_ARCH['num_epochs'])

    critical = training.get('critical_species', {})
    CRITICAL_SPECIES_CONFIG['critical_radicals'] = critical.get('critical_radicals', CRITICAL_SPECIES_CONFIG['critical_radicals'])
    CRITICAL_SPECIES_CONFIG['critical_pollutants'] = critical.get('critical_pollutants', CRITICAL_SPECIES_CONFIG['critical_pollutants'])
    CRITICAL_SPECIES_CONFIG['critical_weight'] = critical.get('critical_weight', CRITICAL_SPECIES_CONFIG['critical_weight'])
    CRITICAL_SPECIES_CONFIG['normal_weight'] = critical.get('normal_weight', CRITICAL_SPECIES_CONFIG['normal_weight'])


# ======================
# ======================
def convert_model_to_low_version(model_type, models_dir, output_dir):
    """modelTorchScriptNormalization parameterstxt"""
    
    converted_models_dir = os.path.join(output_dir, 'converted_models')
    output_dir = os.path.join(converted_models_dir, f'{model_type}_model')
    os.makedirs(output_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, f'InferFlame_model_{model_type}_final.pth')
    script_output_path = os.path.join(output_dir, 'model.pt')
    norm_params_output_path = os.path.join(output_dir, 'norm_params.txt')
    config_output_path = os.path.join(output_dir, 'model_config.json')
    
    if not os.path.exists(model_path):
        print(f"Warning: {model_path} does not exist,skip{model_type}model")
        return
    
    print(f"Processing {model_type} model...")
    
    saved_data = torch.load(model_path, map_location='cpu')
    
    model_config = saved_data['model_config']
    input_dim = saved_data['input_mean'].shape[0]
    output_dim = saved_data['output_mean'].shape[0]
    
    model = ConfigurableNN(input_dim, output_dim, model_config)
    
    model.load_state_dict(saved_data['model_state_dict'])
    model.eval()
    
    example_input = torch.randn(1, input_dim)
    scripted_model = torch.jit.trace(model, example_input)
    
    torch.jit.save(scripted_model, script_output_path)
    print(f"TorchScriptmodelsaved: {script_output_path}")
    
    def format_array(arr):
        if hasattr(arr, 'numpy'):
            return arr.numpy().tolist()
        else:
            return arr.tolist()
    
    config_data = {
        'input_mean': format_array(saved_data['input_mean']),
        'input_std': format_array(saved_data['input_std']),
        'output_mean': format_array(saved_data['output_mean']),
        'output_std': format_array(saved_data['output_std']),
        'indices': saved_data['indices'],
        'input_dim': input_dim,
        'output_dim': output_dim,
        'hidden_layers': model_config['hidden_layers'],
        'note': 'indices are relative to the filtered state variables (after removing control variables and excluded variables)'
    }
    
    with open(config_output_path, 'w') as f:
        json.dump(config_data, f, indent=2)
    print(f"modelsaved: {config_output_path}")
    
    with open(norm_params_output_path, 'w') as f:
        f.write("# Note: indices are relative to the filtered state variables (after removing control variables and excluded variables)\n")
        f.write("# This means indices start from 0 for the first filtered state variable\n\n")
        
        f.write(f"input_dim\n{input_dim}\n\n")
        f.write(f"output_dim\n{output_dim}\n\n")
        
        f.write("input_mean\n")
        for val in format_array(saved_data['input_mean']):
            f.write(f"{val}\n")
        f.write("\n")
        
        f.write("input_std\n")
        for val in format_array(saved_data['input_std']):
            f.write(f"{val}\n")
        f.write("\n")
        
        f.write("output_mean\n")
        for val in format_array(saved_data['output_mean']):
            f.write(f"{val}\n")
        f.write("\n")
        
        f.write("output_std\n")
        for val in format_array(saved_data['output_std']):
            f.write(f"{val}\n")
        f.write("\n")
        
        f.write("indices\n")
        for idx in saved_data['indices']:
            f.write(f"{idx}\n")
        f.write("\n")
        
        f.write("hidden_layers\n")
        for layer_size in model_config['hidden_layers']:
            f.write(f"{layer_size}\n")
    
    print(f"Normalization parameterssaved: {norm_params_output_path}")
    print(f"saved: {output_dir}")

def save_filtered_InferFlame_data(bin_data, exclude_vars, output_dir, output_prefix=None):
    """
    variablesTXT
    
    bin_data: read_binary_fg_data
        exclude_vars: Variables to exclude
        output_dir: output_prefix:(info'filtered_InferFlame')
    
    dict: Filtered 
    """
    if output_prefix is None:
        output_prefix = 'filtered_InferFlame'
    
    print(f"\n========== Start processing filtered data ==========")
    print(f"Variables to exclude: {exclude_vars}")
    
    InferFlame_data = bin_data['InferFlame_data']
    InferFlame_variable_names = bin_data['InferFlame_variable_names']
    grid_points = bin_data['grid_points']
    cv_size = bin_data['cv_size']
    cv_min = bin_data.get('cv_min', [])
    cv_max = bin_data.get('cv_max', [])
    
    keep_indices = [i for i, name in enumerate(InferFlame_variable_names) 
                   if name not in exclude_vars]
    
    if len(keep_indices) == len(InferFlame_variable_names):
        print("Warning: No variables were excluded!")
    else:
        print(f"Original variable count: {len(InferFlame_variable_names)}")
        print(f"Kept variable count: {len(keep_indices)}")
        print(f"Excluded variable count: {len(InferFlame_variable_names) - len(keep_indices)}")
    
    filtered_variable_names = [InferFlame_variable_names[i] for i in keep_indices]
    filtered_data = InferFlame_data[..., keep_indices]
    
    original_shape = filtered_data.shape
    
    filtered_cv_size = cv_size
    
    excluded_cv_vars = [var for var in exclude_vars 
                       if var in InferFlame_variable_names[:cv_size]]
    if excluded_cv_vars:
        print(f"Warning: Excluded control variables: {excluded_cv_vars}")
        filtered_cv_size = sum(1 for name in filtered_variable_names 
                             if name in InferFlame_variable_names[:cv_size])
        print(f"Adjusted control variable count: {filtered_cv_size}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    metadata_filename = os.path.join(output_dir, f"{output_prefix}_metadata.txt")
    with open(metadata_filename, 'w', encoding='utf-8') as f:
        f.write("# Variable names:\n")
        for i, name in enumerate(filtered_variable_names):
            f.write(f"{name}\n")
        
        f.write("# Grid dimensions:\n")
        f.write(" ".join(map(str, filtered_data.shape[:-1])) + "\n")
        
        f.write("# Original shape:\n")
        f.write(" ".join(map(str, original_shape)) + "\n")
        
        f.write(f"# Control variable size: {filtered_cv_size}\n")
        
        for dim in range(cv_size):
            f.write(f"# Dimension {dim}:\n")
            f.write(f"# Grid points:\n")
            f.write(" ".join(map(str, grid_points[dim].flatten().astype(float))) + "\n")
            if cv_min and len(cv_min) > dim:
                f.write(f"# Min values:\n")
                f.write(" ".join(map(str, cv_min[dim].flatten())) + "\n")
            if cv_max and len(cv_max) > dim:
                f.write(f"# Max values:\n")
                f.write(" ".join(map(str, cv_max[dim].flatten())) + "\n")
    
    print(f"Data save completed")
    print(f"Metadata file: {metadata_filename}")
    
    return {
        'filtered_data': filtered_data,
        'filtered_variable_names': filtered_variable_names,
        'grid_points': grid_points,
        'cv_size': filtered_cv_size,
        'original_shape': original_shape,
        'excluded_vars': exclude_vars,
        'metadata_file': metadata_filename
    }


# ======================
# ======================
class ConfigurableNN(nn.Module):
    def __init__(self, input_size, output_size, arch_config):
        super(ConfigurableNN, self).__init__()
        
        hidden_layers = arch_config['hidden_layers']
        
        self.activation = nn.GELU()
        
        self.layers = nn.ModuleList()
        prev_size = input_size
        
        self.input_fc = nn.Linear(prev_size, hidden_layers[0])
        prev_size = hidden_layers[0]
        
        for i in range(1, len(hidden_layers)):
            fc = nn.Linear(prev_size, hidden_layers[i])
            self.layers.append(fc)
            prev_size = hidden_layers[i]
        
        self.output_fc = nn.Linear(prev_size, output_size)
    
    def forward(self, x):
        x = self.input_fc(x)
        x = self.activation(x)
        
        for layer in self.layers:
            x = layer(x)
            x = self.activation(x)
        
        return self.output_fc(x)

# ======================
# ======================
def get_scheduler(optimizer, total_epochs, min_lr, warmup_epochs):
    """
    learning rate:+ """
    warmup = LinearLR(
        optimizer,
        start_factor=1e-10,
        end_factor=1.0,
        total_iters=warmup_epochs
    )
    
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=total_epochs - warmup_epochs,
        eta_min=min_lr
    )
    
    return SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs]
    )

# ======================
# ======================
def preprocess_special_data(data):
    """
    1. 1e-101e-10
    2. - 1
        - 1
    """
    processed = data.copy()
    
    # processed[processed < 1e-10] = 1e-10
    
    # mask = processed > 1
    # processed[mask] = np.log10(processed[mask])
    # processed[~mask] = -processed[~mask]
    
    return processed

# ======================
# ======================
def filter_excluded_variables(indices, output_var_names, excluded_vars, group_type):
    """
    Filtered variables,Filtervariables
    """
    if not excluded_vars:
        return indices, [output_var_names[i] for i in indices]
    
    new_indices = []
    new_var_names = []
    
    for idx in indices:
        var_name = output_var_names[idx]
        if var_name not in excluded_vars:
            new_indices.append(idx)
            new_var_names.append(var_name)
    
    print(f"\nFilter {group_type} variables:")
    print(f"  Original count: {len(indices)}")
    print(f"  Filtered : {len(new_indices)}")
    print(f"  variables: {excluded_vars}")
    
    return new_indices, new_var_names

def print_model_info(model, name, output_size, arch_config, enabled=True):
    """
    model
    """
    status = "enabled" if enabled else "disabled"
    print(f"\n{name} model [{status}]:")
    if enabled:
        print(f"Input size: {model.input_fc.in_features}, output size: {output_size}")
        print(f"Hidden layers: {arch_config['hidden_layers']}")
        print(f"Activation: {arch_config['activation']}")
        print(f"Epochs: {arch_config['num_epochs']}")
        print(f"Total parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    else:
        print("  modeldisabled")

def create_train_loader(train_dataset, batch_size, num_workers, pin_memory):
    """
    """
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False
    )
    return train_loader

def calculate_gradient_norm(model):
    """
    modelgradient norm
    """
    total_norm = 0.0
    parameters = [p for p in model.parameters() if p.grad is not None]
    for p in parameters:
        param_norm = p.grad.data.norm(2).item()
        total_norm += param_norm ** 2
    total_norm = total_norm ** (1./2)
    return total_norm

def cleanup_resources():
    """
    GPU
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print("  Resources cleaned")

# ======================
# ======================
def train_model(model, train_loader, model_name, group_type, output_var_names_group, 
                arch_config, models_dir, device, critical_species_config=None):
    """
    model
    """
    suffix = group_type
    criterion = nn.MSELoss(reduction='none')
    
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=TRAINING_PARAMS['lr'], 
        weight_decay=TRAINING_PARAMS['weight_decay']
    )
    
    scheduler = get_scheduler(
        optimizer,
        total_epochs=arch_config['num_epochs'],
        min_lr=MODEL_CONFIG['min_lr'],
        warmup_epochs=TRAINING_PARAMS['warmup_epochs']
    )
    
    use_amp = TRAINING_PARAMS['use_amp'] and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    num_outputs = model.output_fc.out_features
    loss_weights = torch.ones(num_outputs, device=device)
    
    critical_mask = torch.zeros(num_outputs, dtype=torch.bool, device=device)
    if group_type == "species" and critical_species_config:
        critical_species = critical_species_config['critical_radicals'] + critical_species_config['critical_pollutants']
        
        for i, name in enumerate(output_var_names_group):
            parts = name.split('_')
            species_name = parts[-1] if len(parts) > 1 else name
            
            if species_name in critical_species:
                critical_mask[i] = True
                loss_weights[i] = critical_species_config['critical_weight']
        
        critical_count = critical_mask.sum().item()
        print(f"  Detected critical species: {critical_count}/{num_outputs}")
        if critical_count > 0:
            critical_names = [name for i, name in enumerate(output_var_names_group) if critical_mask[i]]
            print(f"  Critical species: {critical_names}")
    
    train_loss_history = []
    lr_history = []
    
    print(f"\nStart training {model_name} model,{arch_config['num_epochs']} ..")
    print(f"Use the full dataset for training(no validation set)")
    
    start_time = time.time()
    epoch_times = []
    
    for epoch in range(arch_config['num_epochs']):
        epoch_start_time = time.time()
        model.train()
        epoch_train_loss = 0.0
        epoch_weighted_loss = 0.0
        grad_norm = 0.0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            
            if use_amp:
                with autocast():
                    outputs = model(inputs)
                    per_element_loss = criterion(outputs, targets)
                    weighted_loss = per_element_loss * loss_weights
                    batch_loss = weighted_loss.mean()
                
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(batch_loss).backward()
                
                if (epoch + 1) % TRAINING_PARAMS['print_interval'] == 0:
                    scaler.unscale_(optimizer)
                    grad_norm = calculate_gradient_norm(model)
                
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                per_element_loss = criterion(outputs, targets)
                weighted_loss = per_element_loss * loss_weights
                batch_loss = weighted_loss.mean()
                
                optimizer.zero_grad(set_to_none=True)
                batch_loss.backward()
                
                if (epoch + 1) % TRAINING_PARAMS['print_interval'] == 0:
                    grad_norm = calculate_gradient_norm(model)
                
                optimizer.step()
            
            epoch_train_loss += per_element_loss.mean().item() * inputs.size(0)
            epoch_weighted_loss += batch_loss.item() * inputs.size(0)
        
        scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        lr_history.append(current_lr)
        
        avg_train_loss = epoch_train_loss / len(train_loader.dataset)
        avg_weighted_loss = epoch_weighted_loss / len(train_loader.dataset)
        train_loss_history.append(avg_train_loss)
        
        epoch_duration = time.time() - epoch_start_time
        epoch_times.append(epoch_duration)
        
        if epoch_times:
            avg_epoch_time = sum(epoch_times) / len(epoch_times)
        else:
            avg_epoch_time = epoch_duration
            
        remaining_epochs = arch_config['num_epochs'] - epoch - 1
        remaining_time = timedelta(seconds=int(avg_epoch_time * remaining_epochs))
        est_completion = datetime.now() + remaining_time
        
        if (epoch + 1) % TRAINING_PARAMS['print_interval'] == 0:
            print(f'{model_name} Epoch [{epoch+1}/{arch_config["num_epochs"]}], '
                  f'learning rate: {current_lr:.3e}, ' 
                  f'training loss: {avg_train_loss:.6f}, '
                  f'weighted loss: {avg_weighted_loss:.6f}, '
                  f'gradient norm: {grad_norm:.4f}, '
                  f'epoch time: {epoch_duration:.2f}s, '
                  f'remaining time: {remaining_time}, '
                  f'estimated completion: {est_completion.strftime("%Y-%m-%d %H:%M:%S")}')
    
    end_time = time.time()
    training_time = end_time - start_time
    
    print(f"{model_name} training completed, elapsed {training_time:.2f} s")
    
    lr_history_path = os.path.join(models_dir, f'lr_history_{suffix}.npy')
    np.save(lr_history_path, np.array(lr_history))
    
    return train_loss_history, training_time

# ======================
# ======================
def main():
    """
    """
    print("="*60)
    print("Start InferFlame neural network training")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    print(f"model: learning rate={MODEL_CONFIG['min_lr']}")
    
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(RANDOM_SEED)
    
    print("\n" + "="*50)
    print("Reading configuration and save path")
    print("="*50)
    path_info = get_save_path()
    config = path_info['config']
    output_dir = path_info['output_dir']
    save_path_root = path_info['save_path_root']

    apply_training_config_from_toml(config)
    print(f"Applied training configuration: batch_size={TRAINING_PARAMS['batch_size']}, lr={TRAINING_PARAMS['lr']}, warmup_epochs={TRAINING_PARAMS['warmup_epochs']}, print_interval={TRAINING_PARAMS['print_interval']}")
    print(f"Training switches: special={TRAIN_SWITCH['train_special']}, species={TRAIN_SWITCH['train_species']}, other={TRAIN_SWITCH['train_other']}")

    models_dir = os.path.join(output_dir, 'saved_models')
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        print(f"model: {models_dir}")
    
    converted_models_dir = os.path.join(output_dir, 'converted_models')
    os.makedirs(converted_models_dir, exist_ok=True)
    print(f"model: {converted_models_dir}")
    
    binary_file_path = os.path.join(output_dir, 'database')
    print(f"Binary file path: {binary_file_path}")
    
    if not os.path.exists(binary_file_path):
        print(f"Error: file does not exist: {binary_file_path}")
        sys.exit(1)
    
    print("\n" + "="*50)
    print("Reading binary file data")
    print("="*50)
    try:
        binary_data = read_binary_fg_data(binary_file_path)
        
        filtered_data_info = save_filtered_InferFlame_data(binary_data, ALL_EXCLUDED_VARS, converted_models_dir)

        InferFlame_data = binary_data['InferFlame_data']
        InferFlame_variable_names = binary_data['InferFlame_variable_names']
        cv_size = binary_data['cv_size']
        
        print(f"Data loaded successfully, shape: {InferFlame_data.shape}")
        print(f"control variable dimension count (cv_size): {cv_size}")
        print(f"variables: {len(InferFlame_variable_names)}")
        print(f"first 10variables: {InferFlame_variable_names[:10]}")
        
    except Exception as e:
        print(f"Error: Failed to read binary file: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    species_names = config.get("interpolate", {}).get("species_list", {}).get("species", [])
    if not species_names:
        species_names = config.get("interpolate_species_list", {}).get("species", [])
    if not species_names:
        species_names = config.get("species_list", {}).get("species", [])
    
    print(f"\nRead from configuration {len(species_names)} species")
    
    n_vars = InferFlame_data.shape[-1]  
    non_cv_size = n_vars - cv_size
    
    input_data = InferFlame_data[..., :cv_size].reshape(-1, cv_size)
    output_data = InferFlame_data[..., cv_size:].reshape(-1, non_cv_size)
    
    output_var_names = [name for name in InferFlame_variable_names[cv_size:]]
    
    special_indices_original = []
    species_indices_original = []
    other_indices_original = []
    
    for i, name in enumerate(output_var_names):
        if 'SOURCE' in name or 'HRR' in name:
            special_indices_original.append(i)
        elif any(name == species for species in species_names):
            species_indices_original.append(i)
        else:
            other_indices_original.append(i)
    
    print(f"\nvariables:")
    print(f"variables (SOURCE/HRR): {len(special_indices_original)}")
    print(f"Chemical species mass fractions: {len(species_indices_original)}")
    print(f"variables: {len(other_indices_original)}")
    
    special_indices, special_var_names = filter_excluded_variables(
        special_indices_original, output_var_names, 
        EXCLUDED_VARIABLES['special'], 'special'
    )
    species_indices, species_var_names = filter_excluded_variables(
        species_indices_original, output_var_names, 
        EXCLUDED_VARIABLES['species'], 'species'
    )
    other_indices, other_var_names = filter_excluded_variables(
        other_indices_original, output_var_names, 
        EXCLUDED_VARIABLES['other'], 'other'
    )
    
    filtered_state_var_indices = []
    filtered_state_var_names = []
    
    for i, name in enumerate(output_var_names):
        if name not in ALL_EXCLUDED_VARS:
            filtered_state_var_indices.append(i)
            filtered_state_var_names.append(name)
    
    print(f"\nFiltervariables:")
    print(f"  variables: {len(output_var_names)}")
    print(f"  Filtervariables: {len(filtered_state_var_names)}")
    print(f"  variables: {len(ALL_EXCLUDED_VARS)}")
    
    var_name_to_filtered_index = {name: idx for idx, name in enumerate(filtered_state_var_names)}
    
    special_indices_in_filtered = [var_name_to_filtered_index[name] for name in special_var_names]
    species_indices_in_filtered = [var_name_to_filtered_index[name] for name in species_var_names]
    other_indices_in_filtered = [var_name_to_filtered_index[name] for name in other_var_names]
    
    print(f"\nmodelvariablesFiltervariables:")
    print(f"  variables: {special_indices_in_filtered}")
    print(f"  variables: {species_indices_in_filtered}")
    print(f"  variables: {other_indices_in_filtered}")
    
    def extract_filtered_data(original_indices, excluded_vars, output_var_names, output_data):
        """Filtered """
        filtered_indices = [i for i in original_indices if output_var_names[i] not in excluded_vars]
        if len(filtered_indices) > 0:
            return output_data[:, filtered_indices]
        return None
    
    if TRAIN_SWITCH['train_special']:
        output_special = extract_filtered_data(
            special_indices_original, EXCLUDED_VARIABLES['special'], 
            output_var_names, output_data
        )
    else:
        output_special = None
        
    if TRAIN_SWITCH['train_species']:
        output_species = extract_filtered_data(
            species_indices_original, EXCLUDED_VARIABLES['species'], 
            output_var_names, output_data
        )
    else:
        output_species = None
        
    if TRAIN_SWITCH['train_other']:
        output_other = extract_filtered_data(
            other_indices_original, EXCLUDED_VARIABLES['other'], 
            output_var_names, output_data
        )
    else:
        output_other = None
    
    if TRAIN_SWITCH['train_special'] and output_special is not None:
        print("\n SOURCE/HRR variables...")
        print(f"Before preprocessing: min={np.min(output_special):.2e}, max={np.max(output_special):.2e}")
        
        output_special = preprocess_special_data(output_special)
        
        print(f"After preprocessing: min={np.min(output_special):.2e}, max={np.max(output_special):.2e}")
    
    input_mean = np.mean(input_data, axis=0)
    input_std = np.std(input_data, axis=0, ddof=1)
    
    if TRAIN_SWITCH['train_special'] and output_special is not None:
        output_special_mean = np.mean(output_special, axis=0)
        output_special_std = np.std(output_special, axis=0, ddof=1)
    if TRAIN_SWITCH['train_species'] and output_species is not None:
        output_species_mean = np.mean(output_species, axis=0)
        output_species_std = np.std(output_species, axis=0, ddof=1)
    if TRAIN_SWITCH['train_other'] and output_other is not None:
        output_other_mean = np.mean(output_other, axis=0)
        output_other_std = np.std(output_other, axis=0, ddof=1)
    
    norm_input_data = (input_data - input_mean) / input_std
    if TRAIN_SWITCH['train_special'] and output_special is not None:
        norm_output_special = (output_special - output_special_mean) / output_special_std
    if TRAIN_SWITCH['train_species'] and output_species is not None:
        norm_output_species = (output_species - output_species_mean) / output_species_std
    if TRAIN_SWITCH['train_other'] and output_other is not None:
        norm_output_other = (output_other - output_other_mean) / output_other_std
    
    input_tensor = torch.tensor(norm_input_data, dtype=torch.float32)
    if TRAIN_SWITCH['train_special'] and output_special is not None:
        output_special_tensor = torch.tensor(norm_output_special, dtype=torch.float32)
    if TRAIN_SWITCH['train_species'] and output_species is not None:
        output_species_tensor = torch.tensor(norm_output_species, dtype=torch.float32)
    if TRAIN_SWITCH['train_other'] and output_other is not None:
        output_other_tensor = torch.tensor(norm_output_other, dtype=torch.float32)
    
    def create_train_dataset(input_tensor, output_tensor):
        if output_tensor is None:
            return None
        train_dataset = TensorDataset(input_tensor, output_tensor)
        print(f"  Training set size: {len(train_dataset):,} samples")
        return train_dataset
    
    if TRAIN_SWITCH['train_special']:
        print("\nvariables:")
        train_dataset_special = create_train_dataset(input_tensor, output_special_tensor)
    if TRAIN_SWITCH['train_species']:
        print("\nCreating species dataset:")
        train_dataset_species = create_train_dataset(input_tensor, output_species_tensor)
    if TRAIN_SWITCH['train_other']:
        print("\nvariables:")
        train_dataset_other = create_train_dataset(input_tensor, output_other_tensor)
    
    if TRAIN_SWITCH['train_special'] and train_dataset_special is not None:
        train_loader_special = create_train_loader(
            train_dataset_special, 
            TRAINING_PARAMS['batch_size'], 
            TRAINING_PARAMS['num_workers'], 
            TRAINING_PARAMS['pin_memory']
        )
    else:
        train_loader_special = None
    
    if TRAIN_SWITCH['train_species'] and train_dataset_species is not None:
        train_loader_species = create_train_loader(
            train_dataset_species, 
            TRAINING_PARAMS['batch_size'], 
            TRAINING_PARAMS['num_workers'], 
            TRAINING_PARAMS['pin_memory']
        )
    else:
        train_loader_species = None
    
    if TRAIN_SWITCH['train_other'] and train_dataset_other is not None:
        train_loader_other = create_train_loader(
            train_dataset_other, 
            TRAINING_PARAMS['batch_size'], 
            TRAINING_PARAMS['num_workers'], 
            TRAINING_PARAMS['pin_memory']
        )
    else:
        train_loader_other = None
    
    print("\n" + "="*50)
    print("Start training...")
    print("="*50)
    print(f"Training switches: special={TRAIN_SWITCH['train_special']}, "
          f"species={TRAIN_SWITCH['train_species']}, "
          f"other={TRAIN_SWITCH['train_other']}")
    print("Use the full dataset for training(no validation set)")
    
    special_loss, special_time = None, 0
    species_loss, species_time = None, 0
    other_loss, other_time = None, 0
    
    if TRAIN_SWITCH['train_special'] and train_loader_special is not None:
        try:
            print("\n" + "="*50)
            print("model")
            print("="*50)
            
            model_special = ConfigurableNN(cv_size, len(special_indices_in_filtered), SPECIAL_MODEL_ARCH).to(device)
            print_model_info(model_special, "model (SOURCE/HRR)", len(special_indices_in_filtered), SPECIAL_MODEL_ARCH, True)
            
            special_loss, special_time = train_model(
                model_special, train_loader_special,
                "model (SOURCE/HRR)", "special", special_var_names, 
                SPECIAL_MODEL_ARCH, models_dir, device, CRITICAL_SPECIES_CONFIG
            )
            
            save_model_final(
                model_special, "special", special_indices_in_filtered,
                input_mean, input_std, output_special_mean, output_special_std,
                special_loss, models_dir
            )
            
            del model_special, train_loader_special
            cleanup_resources()
        except Exception as e:
            print(f"model: {e}")
            raise
    
    if TRAIN_SWITCH['train_species'] and train_loader_species is not None:
        try:
            print("\n" + "="*50)
            print("model")
            print("="*50)
            
            cleanup_resources()
            
            model_species = ConfigurableNN(cv_size, len(species_indices_in_filtered), SPECIES_MODEL_ARCH).to(device)
            print_model_info(model_species, "model", len(species_indices_in_filtered), SPECIES_MODEL_ARCH, True)
            
            species_loss, species_time = train_model(
                model_species, train_loader_species,
                "model", "species", species_var_names, 
                SPECIES_MODEL_ARCH, models_dir, device, CRITICAL_SPECIES_CONFIG
            )
            
            save_model_final(
                model_species, "species", species_indices_in_filtered,
                input_mean, input_std, output_species_mean, output_species_std,
                species_loss, models_dir
            )
            
            del model_species, train_loader_species
            cleanup_resources()
        except Exception as e:
            print(f"model: {e}")
            raise
    
    if TRAIN_SWITCH['train_other'] and train_loader_other is not None:
        try:
            print("\n" + "="*50)
            print("other-variable model")
            print("="*50)
            
            cleanup_resources()
            
            model_other = ConfigurableNN(cv_size, len(other_indices_in_filtered), OTHER_MODEL_ARCH).to(device)
            print_model_info(model_other, "other-variable model", len(other_indices_in_filtered), OTHER_MODEL_ARCH, True)
            
            other_loss, other_time = train_model(
                model_other, train_loader_other,
                "other-variable model", "other", other_var_names, 
                OTHER_MODEL_ARCH, models_dir, device, CRITICAL_SPECIES_CONFIG
            )
            
            save_model_final(
                model_other, "other", other_indices_in_filtered,
                input_mean, input_std, output_other_mean, output_other_std,
                other_loss, models_dir
            )
            
            del model_other, train_loader_other
            cleanup_resources()
        except Exception as e:
            print(f"other-variable model: {e}")
            raise
    
    total_time = special_time + species_time + other_time
    print(f"\n!")
    print(f"{total_time:.2f} s")
    print(f"model: {models_dir}")
    
    if TRAIN_SWITCH['train_special']:
        print(f"model: {special_time:.2f} s")
    if TRAIN_SWITCH['train_species']:
        print(f"model: {species_time:.2f} s")
    if TRAIN_SWITCH['train_other']:
        print(f"other-variable model: {other_time:.2f} s")
    
    create_training_summary(
        path_info, models_dir, InferFlame_data, cv_size, InferFlame_variable_names,
        special_indices_in_filtered, species_indices_in_filtered, other_indices_in_filtered,
        total_time, special_time, species_time, other_time,
        filtered_state_var_names
    )
    
    print(f"\nsaved: {os.path.join(models_dir, 'training_summary.txt')}")
    
    print("\n" + "="*50)
    print("model")
    print("="*50)
    
    model_types = ['special', 'species', 'other']
    
    for model_type in model_types:
        convert_model_to_low_version(model_type, models_dir, output_dir)
    
    return {
        'special_loss': special_loss,
        'species_loss': species_loss,
        'other_loss': other_loss,
        'total_time': total_time,
        'models_dir': models_dir
    }

def save_model_final(model, group_type, indices, input_mean, input_std, 
                     output_mean, output_std, loss_history, models_dir):
    """
    model
    
    indices: modelvariablesFiltervariables
    """
    suffix = group_type
    
    if group_type == "special":
        arch_config = SPECIAL_MODEL_ARCH
    elif group_type == "species":
        arch_config = SPECIES_MODEL_ARCH
    else:  # other
        arch_config = OTHER_MODEL_ARCH
    
    final_save_dict = {
        'model_state_dict': model.state_dict(),
        'input_mean': input_mean,
        'input_std': input_std,
        'output_mean': output_mean,
        'output_std': output_std,
        'indices': indices,
        'model_config': {
            'hidden_layers': arch_config['hidden_layers'],
            'activation': arch_config['activation'],
            'num_epochs': arch_config['num_epochs'],
        },
        'train_loss_history': loss_history,
    }
    
    model_path = os.path.join(models_dir, f'InferFlame_model_{suffix}_final.pth')
    loss_history_path = os.path.join(models_dir, f'loss_history_{suffix}.npy')
    
    torch.save(final_save_dict, model_path)
    np.save(loss_history_path, np.array(loss_history))
    
    print(f"{group_type.capitalize()} model saved: {model_path}")
    print(f"  {len(indices)}")
    if indices:
        print(f"  {min(indices)} - {max(indices)}")
    print(f"  Filtervariables(variablesvariables)")

def create_training_summary(path_info, models_dir, InferFlame_data, cv_size, InferFlame_variable_names,
                            special_indices, species_indices, other_indices,
                            total_time, special_time, species_time, other_time,
                            filtered_state_var_names=None):
    """
    """
    summary_path = os.path.join(models_dir, 'training_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Paths\n")
        f.write(f"============\n")
        f.write(f"Config path: {path_info['config_path']}\n")
        f.write(f"Save root: {path_info['save_path_root']}\n")
        f.write(f"Output directory: {path_info['output_dir']}\n")
        f.write(f"Models directory: {models_dir}\n\n")
        
        f.write(f"Data\n")
        f.write(f"========\n")
        f.write(f"Data shape: {InferFlame_data.shape}\n")
        f.write(f"Control variable dimension count: {cv_size}\n")
        f.write(f"Total variable count: {len(InferFlame_variable_names)}\n")
        f.write(f"Special variable count: {len(special_indices)}\n")
        f.write(f"Species variable count: {len(species_indices)}\n")
        f.write(f"Other variable count: {len(other_indices)}\n\n")
        
        f.write(f"Training\n")
        f.write(f"========\n")
        f.write(f"Train special: {TRAIN_SWITCH['train_special']}\n")
        f.write(f"Train species: {TRAIN_SWITCH['train_species']}\n")
        f.write(f"Train other: {TRAIN_SWITCH['train_other']}\n")
        f.write(f"Batch size: {TRAINING_PARAMS['batch_size']}\n")
        f.write(f"Learning rate: {TRAINING_PARAMS['lr']}\n")
        f.write(f"Warmup epochs: {TRAINING_PARAMS['warmup_epochs']}\n\n")
        
        f.write(f"Excluded variables\n")
        f.write(f"==========\n")
        f.write(f"Special: {EXCLUDED_VARIABLES['special']}\n")
        f.write(f"Species: {EXCLUDED_VARIABLES['species']}\n")
        f.write(f"Other: {EXCLUDED_VARIABLES['other']}\n")
        f.write(f"All excluded: {ALL_EXCLUDED_VARS}\n\n")
        
        f.write(f"Filtered variables\n")
        f.write(f"========\n")
        f.write(f"Filtered state variable count: {len(filtered_state_var_names) if filtered_state_var_names else 'N/A'}\n")
        f.write(f"Special indices: {special_indices}\n")
        f.write(f"Species indices: {species_indices}\n")
        f.write(f"Other indices: {other_indices}\n\n")
        
        if filtered_state_var_names:
            f.write(f"Filtered variable names\n")
            f.write(f"==================\n")
            for idx, name in enumerate(filtered_state_var_names):
                f.write(f"{idx}: {name}\n")
            f.write("\n")
        
        f.write(f"Timing\n")
        f.write(f"========\n")
        f.write(f"Total time: {total_time:.2f} s\n")
        if TRAIN_SWITCH['train_special']:
            f.write(f"Special model: {special_time:.2f} s\n")
        if TRAIN_SWITCH['train_species']:
            f.write(f"Species model: {species_time:.2f} s\n")
        if TRAIN_SWITCH['train_other']:
            f.write(f"other-variable model: {other_time:.2f} s\n")

# ======================
# ======================
if __name__ == "__main__":
    try:
        results = main()
        print("\n" + "="*60)
        print("Training completed")
        print("="*60)
    except KeyboardInterrupt:
        print("\n\n")
        sys.exit(1)
    except Exception as e:
        print(f"\nerror: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
