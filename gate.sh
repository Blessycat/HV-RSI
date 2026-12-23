#!/usr/bin/env bash
# For direct calls from a configured HV-RSI gate environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec "${VRSI_PYTHON:-python3}" -m verl_rsi.gate "$@"
