# H2_O2_H2O Case Preparation

## Pre-calculation Steps
Before starting the calculation, run the following OpenFOAM commands in order:

1. `blockMesh`
   - Generate the computational mesh.
   - This step creates the base mesh structure according to `blockMeshDict`.

2. `topoSet`
   - Define regions or select specific cells based on `topoSetDict`.
   - Commonly used before applying boundary conditions or creating patches with `createPatch`.

3. `createPatch`
   - Create or update mesh patches.
   - Typically used to generate new boundary patches or fix existing patch definitions.

## Example Workflow
```bash
blockMesh
topoSet
createPatch
```

> After completing these three steps, you can proceed to the next solver steps.
