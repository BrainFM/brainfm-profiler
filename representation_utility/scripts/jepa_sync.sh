#!/usr/bin/env bash
# Copy what scripts/jepa3d.py needs to the GPU server, or pull results back.
#
#   SERVER=user@host REMOTE=~/brainfm-profiler bash scripts/jepa_sync.sh push   # code + index + volume cache
#   SERVER=user@host REMOTE=~/brainfm-profiler bash scripts/jepa_sync.sh pull   # logs, checkpoints, embeddings
#
# Push sends only preprocessed volumes (outputs/jepa_cache), never the original NIfTI files.
# Build the cache first: python scripts/jepa_build_cache.py
#
# On the server, once:
#   cd $REMOTE/representation_utility && python -m venv .venv && source .venv/bin/activate
#   pip install torch --index-url https://download.pytorch.org/whl/cu124   # match the server's CUDA
#   pip install numpy pandas pyarrow scikit-learn scipy nibabel matplotlib joblib   # or: pip install -r requirements.txt
#   python scripts/jepa3d.py --smoke --size base
#   python scripts/jepa3d.py --run t --size base --batch 32 --compile --max-steps 60   # timing
set -euo pipefail
: "${SERVER:?set SERVER=user@host}"
: "${REMOTE:?set REMOTE=path on the server, e.g. ~/brainfm-profiler}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"   # representation_utility/
R="$REMOTE/representation_utility"

case "${1:-}" in
  push)
    ssh "$SERVER" "mkdir -p $R/scripts $R/configs $R/outputs $R/logs $R/weights"
    rsync -av --exclude __pycache__ "$HERE/scripts/" "$SERVER:$R/scripts/"
    rsync -av "$HERE/configs/" "$SERVER:$R/configs/"
    [ -f "$HERE/requirements.txt" ] && rsync -av "$HERE/requirements.txt" "$SERVER:$R/"
    rsync -av "$HERE/outputs/file_index.parquet" "$SERVER:$R/outputs/"
    rsync -a --progress "$HERE/outputs/jepa_cache/" "$SERVER:$R/outputs/jepa_cache/"
    ;;
  pull)
    rsync -av --include 'jepa3d_*.csv' --exclude '*' "$SERVER:$R/logs/" "$HERE/logs/"
    rsync -av --include 'emb_jepa_*.parquet' --exclude '*' "$SERVER:$R/outputs/" "$HERE/outputs/"
    rsync -av "$SERVER:$R/weights/jepa3d/" "$HERE/weights/jepa3d/"
    ;;
  *)
    echo "usage: SERVER=user@host REMOTE=path bash $0 push|pull" >&2; exit 1 ;;
esac
