#!/bin/bash
#SBATCH --job-name=grids_buildup
#SBATCH --error=grids_buildup_%j.err
#SBATCH --output=grids_buildup_%j.out
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00

module load slurm

# FEW environment on the cluster
source /home/ngrillo/few_env/bin/activate

# numba compiles FEW's kernels on first use; keep its cache somewhere fast and writable
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_cache_${USER}
mkdir -p "$NUMBA_CACHE_DIR"

# submit from grid_building (sbatch shell-files/run_grids_buildup.sh): the job runs there, next to grids_buildup.py
# writes  outputs/fewnodes_A.npz, outputs/fewnodes_B.npz, outputs/mask3d_A.npz, outputs/mask3d_B.npz
cd "$SLURM_SUBMIT_DIR"

python3 -u ./grids_buildup.py
