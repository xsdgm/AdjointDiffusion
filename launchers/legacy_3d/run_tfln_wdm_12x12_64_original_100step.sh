#!/usr/bin/env bash
set -euo pipefail

# Canonical launcher for the restored 12x12-um, 64x64, original-attention WDM
# configuration.  Keep the legacy filename as the implementation target so
# existing automation remains compatible.
exec bash "$(dirname "$0")/run_tfln_wdm_12x12_taper_100step.sh" "$@"
