#!/bin/bash
#SBATCH --job-name=plot_box
#SBATCH --error=plot_box_%j.err
#SBATCH --output=plot_box_%j.out
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00

module load slurm

# same environment as the other jobs (needs numpy + matplotlib; FEW is not needed here)
source /home/ngrillo/few_env/bin/activate

# matplotlib writes a font cache; keep it somewhere writable
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_cache_${USER}
mkdir -p "$MPLCONFIGDIR"

# submit from grid_building (sbatch shell-files/run_plot_box.sh): the job runs there, next to plot_box.py
# reads   outputs/box_limits.json (written by cut_grid.py), outputs/mask3d_A/B.npz, outputs/fewnodes_A/B.npz
# writes  plots/plot3_largest_box.png, plots/plot4_largest_box_physical.png,
#         plots/plot5_projections.png, plots/plot6_projections_physical.png
cd "$SLURM_SUBMIT_DIR"

python3 -u ./plot_box.py .
