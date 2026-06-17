# CPU Solver Examples

The CPU examples intentionally do not include precomputed InferFlame `database` tables.

Each example directory contains the tabulation configuration that corresponds to that case:

- `2D_SandiaD/config_SandiaTUD_Piloted_CH4_Air_Jet_Flames.toml`
- `3streams_ch4_h2_o2_h2o/config_3streams_ch4_h2_o2_h2o.toml`

Use the matching configuration file in `InferFlame-v1.0` to generate the `database`, or copy the example configuration back into the tabulation workflow and select it through `config_loader.toml`.

Note: the `database` required by the CPU solver must be built from the configuration file stored with the corresponding example. Do not use a database generated from a different stream setup, species list, or grid layout.

The CPU solver reads the table from the path configured in `constant/combustionProperties`:

```foam
InferFlameDir "database";
```

Run a prepared CPU example with:

```bash
cd /path/to/InferFlameSolverCPU/examples/<case>
rhoInferFlameFoam
```
