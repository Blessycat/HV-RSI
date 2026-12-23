#!/usr/bin/env bash
# RedRSI copies this file to the run directory. Resolve the adapter from the launcher.
set -euo pipefail
cd "${VRSI_ROOT:?}"
unset PYTHONPATH
exec "${VRSI_PYTHON:?}" -m verl_rsi.gate "$@"
