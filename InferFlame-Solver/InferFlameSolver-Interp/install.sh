#!/bin/bash
  
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

if [ -z "$WM_OPTIONS" ]; then
    WM_OPTIONS="linux64GccDPInt32Opt"
    echo "Warning: WM_OPTIONS not set, using default: $WM_OPTIONS"
fi

GENERATED_BASHRC="$SCRIPT_DIR/bashrc"

mkdir -p "$SCRIPT_DIR/platforms/$WM_OPTIONS/lib"
mkdir -p "$SCRIPT_DIR/platforms/$WM_OPTIONS/bin"
mkdir -p "$SCRIPT_DIR/src_gpu_InferFlame/build"

cat << EOF > "$GENERATED_BASHRC"
# InferFlame Environment Variables
export InferFlame_SRC="$SCRIPT_DIR/src"
export InferFlame_APP="$SCRIPT_DIR/applications"
export InferFlame_LIBBIN="$SCRIPT_DIR/platforms/$WM_OPTIONS/lib"
export InferFlame_APPBIN="$SCRIPT_DIR/platforms/$WM_OPTIONS/bin"
export InferFlame_GPU_BUILD="$SCRIPT_DIR/src_gpu_InferFlame/build"

# Add to PATH
export PATH="\$InferFlame_APPBIN:\$InferFlame_GPU_BUILD:\$PATH"

# Add to LD_LIBRARY_PATH (important for shared libraries)
export LD_LIBRARY_PATH="\$InferFlame_LIBBIN:\$InferFlame_GPU_BUILD:\$LD_LIBRARY_PATH"

echo "Environment loaded for InterFlameSolver-Interp!"
EOF

echo "Generated bashrc file at: $GENERATED_BASHRC"
echo "alias loadinf-interp='source $GENERATED_BASHRC'" >> $HOME/.bashrc
echo "The environment file has been added to \$HOME/.bashrc."
echo "Type 'source \$HOME/.bashrc' to update the environment."
echo "Type 'loadinf-interp' before using the InferFlame solver."

