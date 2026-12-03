#!/bin/bash
#SBATCH --job-name=plot_nodes
#SBATCH --error=plot_nodes_%j.err
#SBATCH --output=plot_nodes_%j.out
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00

module load slurm

# same environment as the grid job (needs numpy + matplotlib; FEW is not needed here)
source /home/ngrillo/few_env/bin/activate

# matplotlib writes a font cache; keep it somewhere writable
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_cache_${USER}
mkdir -p "$MPLCONFIGDIR"

# submit from grid_building (sbatch shell-files/run_plot_nodes.sh): the job runs there, next to plot_nodes.py
# reads   outputs/fewnodes_A.npz, outputs/fewnodes_B.npz
# writes  plots/plot1_slice_fractions.png, plots/plot2_p_e_plane.png
cd "$SLURM_SUBMIT_DIR"

python3 -u ./plot_nodes.py .
