# Paths and environment shared by the SLURM scripts. Edit before use.
export CODE="$HOME/Vector-merging"
export WORK="$HOME/scratch/vector-merging"
export CONDA_ENV="vector-merging"

export HF_HOME="$WORK/hf_cache"
export WAV16K_ROOT="$WORK/wav16k"
export DATA="$WORK/data"
export TASK_VECTORS="$WORK/task_vectors.pt"
export RUNS="$CODE/results/runs"
export LOGS="$CODE/logs"

mkdir -p "$HF_HOME" "$WAV16K_ROOT" "$DATA" "$RUNS" "$LOGS"
