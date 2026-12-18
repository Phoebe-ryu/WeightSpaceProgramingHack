#!/bin/bash

set -euo pipefail
mkdir -p logs
LOG="logs/wsp.log"

exec > >(tee -a "$LOG") 2>&1

uv run wsp_run.py "$@"
