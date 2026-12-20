#!/usr/bin/env bash
source "$(dirname "$0")/btp_common.sh"
remote 'whoami; hostname; uname -r; head -1 /etc/os-release; pwd; df -h . ~
command -v python accelerate tmux rsync nvidia-smi
if command -v nvcc; then nvcc --version; else echo "nvcc not on PATH"; fi
timeout -k 3 30 python -I -B -c "import sys, torch; print(sys.version, torch.__version__, torch.version.cuda, torch.cuda.is_available())"
timeout -k 3 15 nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv'
