#!/bin/bash
#SBATCH --job-name=cut_grid
#SBATCH --error=cut_grid_%j.err
#SBATCH --output=cut_grid_%j.out
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00

module load slurm

# same environment as the other jobs
source /home/ngrillo/few_env/bin/activate

# matplotlib writes a font cache; keep it somewhere writable
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_cache_${USER}
mkdir -p "$MPLCONFIGDIR"

# submit from grid_building (sbatch shell-files/run_cut_grid.sh): the job runs there, next to cut_grid.py
# reads   outputs/mask3d_A.npz, outputs/mask3d_B.npz
# writes  outputs/box_limits.json
cd "$SLURM_SUBMIT_DIR"

python3 -u ./cut_grid.py .
