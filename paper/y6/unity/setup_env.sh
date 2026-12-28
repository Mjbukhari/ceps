#!/bin/bash
# One-time setup on Unity, run on the login node from this folder:   bash setup_env.sh
# Makes a Python environment inside this folder (on /work, not in the small home folder) and writes env.sh.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
module load conda/latest
source "$(conda info --base)/etc/profile.d/conda.sh"
if [ ! -d "$HERE/y6env" ]; then conda create -y --prefix "$HERE/y6env" python=3.12; fi
conda activate "$HERE/y6env"
python -m pip install --upgrade pip
python -m pip install "pyscf==2.15.1" "cupy-cuda12x==13.6.0" fastrlock "gpu4pyscf-cuda12x==1.9.4" gpu4pyscf-libxc-cuda12x \
    numpy scipy nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12 nvidia-cusolver-cu12 \
    nvidia-cusparse-cu12 nvidia-cufft-cu12 nvidia-curand-cu12
cat > "$HERE/env.sh" <<EOT
module load conda/latest
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HERE/y6env"
for d in "$HERE"/y6env/lib/python3.12/site-packages/nvidia/*/lib; do export LD_LIBRARY_PATH="\$d:\$LD_LIBRARY_PATH"; done
EOT
python -c "import pyscf, numpy, scipy; print('pyscf', pyscf.__version__, 'OK')"
echo "Setup finished. Next: sbatch gpu_test.sbatch"
