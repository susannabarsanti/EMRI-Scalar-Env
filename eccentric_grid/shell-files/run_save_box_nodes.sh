#!/bin/bash
#SBATCH --job-name=save_box_nodes
#SBATCH --error=save_box_nodes_%j.err
#SBATCH --output=save_box_nodes_%j.out
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00

module load slurm

# same environment as the other jobs (needs numpy; FEW is not needed here)
source /home/ngrillo/few_env/bin/activate

# matplotlib is imported by the script and writes a font cache; keep it somewhere writable
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_cache_${USER}
mkdir -p "$MPLCONFIGDIR"

# submit from grid_building (sbatch shell-files/run_save_box_nodes.sh): the job runs there, next to save_box_nodes.py
# reads   outputs/box_limits.json (written by cut_grid.py), outputs/fewnodes_A.npz, outputs/fewnodes_B.npz
# writes  outputs/box_nodes_A.npz, outputs/box_nodes_B.npz
cd "$SLURM_SUBMIT_DIR"

python3 -u ./save_box_nodes.py .
