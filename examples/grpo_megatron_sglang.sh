#!/usr/bin/env bash
# Compatibility entry point. Keep SGLang as the default in the shared recipe.
set -euo pipefail
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/grpo_megatron.sh" "$@"
