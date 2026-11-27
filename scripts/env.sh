#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/home/honsen/anaconda3/envs/pdiff
export PATH="$CUDA_HOME/bin:/usr/bin:/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.6
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export MVIL_3DSSG_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/3DSSG_subset"
export MVIL_3RSCAN_ROOT="$(dirname -- "$MVIL_3DSSG_ROOT")/3RScan_binary"
export MVIL_3DSSG_FILES=/home/honsen/work1/SGG_dataset/3DSSG_files/
