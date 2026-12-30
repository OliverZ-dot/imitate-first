# Source from the repository root after installing the simulator dependencies.
export PYTHONPATH="$PWD/benchmark/vendor/swm:$PWD:${PYTHONPATH:-}"
export PYGAME_HIDE_SUPPORT_PROMPT=1 SDL_VIDEODRIVER=dummy TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p benchmark/{logs,cache,fits,tables,runs,paired} confirm/{cache,official}

