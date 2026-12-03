#!/bin/bash
#SBATCH --job-name=evaluate_box_fluxes
#SBATCH --error=evaluate_box_fluxes_%j.err
#SBATCH --output=evaluate_box_fluxes_%j.out
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00

module load slurm

# same environment as the other jobs (needs numpy + matplotlib; FEW is not needed here)
source /home/ngrillo/few_env/bin/activate

# matplotlib writes a font cache; keep it somewhere writable
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_cache_${USER}
mkdir -p "$MPLCONFIGDIR"

# submit from grid_building (sbatch shell-files/run_evaluate_box_fluxes.sh): the job runs there, next to
# evaluate_box_fluxes.py, lorenzo_fit.py and lorenzo_scalar_flux.py (the script reads "outputs/..." relative to it)
# reads   outputs/box_nodes_A.npz, outputs/box_nodes_B.npz
# writes  outputs/flux_A.npz, outputs/flux_B.npz and the six example figures plots/flux1_*, flux2_*, flux3_*
cd "$SLURM_SUBMIT_DIR"

python3 -u ./evaluate_box_fluxes.py
