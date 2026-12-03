#!/bin/bash
#SBATCH --job-name=compare_circular
#SBATCH --error=compare_circular_%j.err
#SBATCH --output=compare_circular_%j.out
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

# submit from grid_building (sbatch shell-files/run_compare_circular.sh): the job runs there, next to
# compare_circular.py, lorenzo_fit.py and lorenzo_scalar_flux.py
# reads   tabA_ScalarKerr.dat and tabB_ScalarKerr.dat from mew/data (found automatically: grid_building is
#         inside ModifiedEMRIWaveforms on the cluster; otherwise add the folder as an argument below)
# writes  plots/compare_circular_ratio.png
cd "$SLURM_SUBMIT_DIR"

python3 -u ./compare_circular.py
