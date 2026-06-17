# Introduction to InferFlame

InferFlame is an open-source generalized flamelet tabulation platform for efficient and high-fidelity combustion simulations. It is special to handle complex multi-physics scenarios in an advanced integrated system, such as premixed/diffusion flame modes, wall and radiation heat losses, and multi-stream inlets with varying compositions. InferFlame integrates the individual strengths of [Cantera](https://cantera.org) for automated parallel flamelet generation and tablation, [OpenFOAM](https://openfoam.org) for dedicated combustion solvers, and [PyTorch](https://pytorch.org/) for deep neural network (DNN)-based table compression and efficient data retrieval. It also leverages full GPU acceleration to achieve order-of-magnitude speedups based on [DeepFlame](https://github.com/deepmodeling/deepflame-dev). By providing a standardized, automated, and reproducible toolchain for generalized flamelet tabulation and flame solution, InferFlame empowers the combustion community to advance scientific and industrial innovation in energy and power systems.

# Overview

InferFlame contains two major modules:

- `InferFlame-Tab`: Python flamelet generation, tabulation, plotting, and neural-network training utilities, outputing the thermochemical database.
- `InferFlame-Solver`: OpenFOAM-based solvers that read the database and conduct combustion simulations based on CPU or GPU.

The solvers include:
- `InferFlame-Solver/InferFlameSolver-Interp`: Update thermochemical state based on linear interpolation, applied to only CPU.
- `InferFlame-Solver/InferFlameSolver-ML`: Update thermochemical state based on DNN inference, applied to either CPU or GPU.

The usual workflow is:

1. Select and edit a flamelet configuration in `InferFlame-Tab`.
2. Run the flamelet solver and table generator to create a `database` file.
3. Put that `database` file in the corresponding OpenFOAM case directory.
4. Build and run either the CPU or the GPU solver.

# Repository Layout

- `InferFlame-Tab/`
  - `config_loader.toml`: selects the active case configuration.
  - `config_*.toml`: ready-to-edit flamelet case configurations.
  - `fla.py`: solves flamelets.
  - `tab.py`: builds the InferFlame database table.
  - `plot.py`: plots tabulated fields.
  - `train.py`: trains and converts neural-network models.
  - `SRC/`: flamelet, interpolation, binary I/O, plotting, and training helpers.
  - `mech/`: chemical mechanism files.
- `InferFlame-Solver/InferFlameSolver-Interp/`
  - `install.sh`: creates the local CPU solver environment file.
  - `Allwmake`: builds CPU libraries, solvers, and lookup tools.
  - `applications/`: OpenFOAM solver applications.
  - `src/`: InferFlame table lookup and combustion models.
  - `examples/`: OpenFOAM examples. These examples do not ship a precomputed database table.
- `InferFlame-Solver/InferFlameSolver-ML/`
  - `InferFlameDNNSolver/install.sh`: creates the local ML solver environment file.
  - `InferFlameDNNSolver/src/InferFlameCombNN`: CPU neural-network inference library.
  - `InferFlameDNNSolver/src_gpu_fgm`: GPU/CUDA support library.
  - `InferFlameDNNSolver/applications`: CPU/GPU solver applications and lookup tool.
  - `examples/`: ML solver examples and converted model layout.

# Build and usage: InferFlame-Tab

## Flamelet solution and tabulation
Create a Python environment for InferFlame, which includes [Cantera](https://cantera.org/dev/userguide/python-tutorial.html#):

```bash
conda create -n inferflame python=3.10
conda activate inferflame
conda install -c conda-forge cantera=3.1 tomli numpy scipy matplotlib h5py
```

Select the active configuration in `InferFlame-Tab/config_loader.toml`, then edit the selected `config_*.toml` file. Note that samples of the configuration files are provided. Next, run the flamelet and tabulation workflow as the follows:

```bash
cd InferFlame-Tab
python fla.py
python tab.py
python plot.py
```

After `tab.py` completes, copy or link the generated `database` file into the OpenFOAM solver case directory as `InferFlameDir "database";` in `constant/combustionProperties`. Note that this database is only usable for the `InferFlame-Solver/InferFlameSolver-Interp/` solver on CPU.

## Database training

When the thermochemical `database` is constructed, the DNN surrogate can be further obtained by using `train.py`. It has a stricter PyTorch dependency and a separate environment is recommended:

```bash
conda create -n inferflame_train python=3.8
conda activate inferflame_train
conda install -c pytorch pytorch=1.10.0 cpuonly
```

Run training after the database table has been generated:

```bash
cd InferFlame-Tab
python train.py
```

Converted TorchScript models are written under the configured output directory and can be placed in an ML example case as `converted_models`.

# Build and usage: InferFlame-Solver

## For InferFlameSolver-Interp on CPU

Prerequisites:

- Linux or WSL with Bash.
- OpenFOAM or a compatible `wmake` environment already sourced.
- A C++ compiler supported by the OpenFOAM installation.

Build:

```bash
cd InferFlame-Solver/InferFlameSolver-Interp
bash install.sh
source bashrc
bash Allwmake
```
`Allwmake` builds:

- `src`
- `src/radiationModels`
- `applications/InferFlameFoam`
- `applications/rhoInferFlameFoam`
- `applications/lookUp`
- `applications/lookUpWithT`
- `LEMOSinflowGeneratorMod`

The bashrc file path is also added to `$HOME/.bashrc`and can be loaded by:
```bash
source $HOME/.bashrc
loadinf-interp
```
If to clean built outputs:

```bash
cd InferFlame-Solver/InferFlameSolver-Interp
bash Allwclean
```

## For InferFlameSolver-ML on CPU and GPU

Prerequisites:

- The [DeepFlame-1.3.0 GPU](https://github.com/deepmodeling/deepflame-dev/releases/tag/v1.3.0) installation is required.
- CUDA, LibTorch, AMGX, MPI, and Cantera paths configured for the local DeepFlame-1.3.0 GPU installation.
- Environment variables such as `WM_PROJECT_DIR`, `FOAM_LIBBIN`, `FOAM_SRC`, `DF_ROOT`, `DF_SRC`, `DF_LIBBIN`, `CANTERA_ROOT`, `LIBTORCH_ROOT`, and `AMGX_DIR` in `DeepFlame-1.3.0 GPU` will be used in the current solver.

Create the environment file:

```bash
cd InferFlame-Solver/InferFlameSolver-ML/InferFlameDNNSolver
bash install.sh
source bashrc
```
The bashrc file path is also added to `$HOME/.bashrc` and can be loaded by:
```bash
source $HOME/.bashrc
loadinf-ml
```

Build the CPU neural-network library and CPU applications with `wmake`:

```bash
cd InferFlame-Solver/InferFlameSolver-ML/InferFlameDNNSolver
wmake src/InferFlameCombNN
wmake applications/lookUpDNN
wmake applications/InferFlameFoamCPU
```

Build the GPU support library with CMake:

```bash
cd InferFlame-Solver/InferFlameSolver-ML/InferFlameDNNSolver
cmake -S src_gpu_fgm -B src_gpu_fgm/build -DCMAKE_BUILD_TYPE=Release
cmake --build src_gpu_fgm/build -j
```

Build the GPU solver application with `wmake`:

```bash
cd InferFlame-Solver/InferFlameSolver-ML/InferFlameDNNSolver
wmake applications/InferFlameFoamGPU
```

The GPU solver `Make` files link the GPU support library when `AMGX_DIR` is set. Build `src_gpu_fgm` first so `src_gpu_InferFlame/build/libdfMatrix_InferFlame.so` is available before running `wmake applications/InferFlameFoamGPU`.

# Examples and tutorials

Examples for InferFlameSolver-Interp:

```bash
loadinfinterp
cd InferFlame-Solver/InferFlameSolver-Interp/examples/<case>
rhoInferFlameFoam
```

Examples for InferFlameSolver-ML:

```bash
cd InferFlame-Solver/InferFlameSolver-ML/examples/H2_O2_H2O
blockMesh
topoSet
createPatch
InferFlameFoamCPU (or InferFlameFoamGPU)
```

InferFlame and DeepFlame environments must be sourced before using these solvers.

The tabulation configuration samples can be seen under `InferFlame-Tab`, which are used in the solver tutorials:

- `config_2streams_h2_o2_h2o.toml` generates a two-stream H2/O2/H2O database.
- `config_3streams_ch4_h2_o2_h2o.toml` generates a three-stream CH4/H2/O2/H2O database.
- `config_SandiaTUD_Piloted_CH4_Air_Jet_Flames.toml` is the configuration to use for the Sandia-style CPU example.
