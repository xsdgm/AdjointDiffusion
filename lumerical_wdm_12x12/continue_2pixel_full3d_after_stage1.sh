#!/usr/bin/env bash
set -euo pipefail

status_file="/mnt/c/Users/kylin/Desktop/Lumerical_WDM_12x12_Adjoint400/two_pixel_full3d_adjoint/status.txt"
next_params="/mnt/c/Users/kylin/Desktop/Lumerical_WDM_12x12_Adjoint400/two_pixel_full3d_adjoint/next_candidate_params.npz"
win_python="/mnt/d/Lumerical/v231/python-3.9.9-embed-amd64/python.exe"
win_script='C:\Users\kylin\Desktop\Lumerical_WDM_12x12_Adjoint400\full3d_adjoint_edge_opt.py'
win_mask='C:\Users\kylin\Desktop\Lumerical_WDM_12x12_Adjoint400\two_pixel_cleanup\best_structure_bin_2pixel_cleaned.npz'
win_params='C:\Users\kylin\Desktop\Lumerical_WDM_12x12_Adjoint400\two_pixel_full3d_adjoint\next_candidate_params.npz'

while true; do
    state="$(tr -d '\r\n' < "$status_file" 2>/dev/null || true)"
    if [[ "$state" == "completed" && -f "$next_params" ]]; then
        break
    fi
    if [[ "$state" == "failed" ]]; then
        echo "stage 1 failed; continuation not started"
        exit 1
    fi
    sleep 30
done

"$win_python" "$win_script" \
    --max-iter 25 \
    --initial-params "$win_params" \
    --mask "$win_mask" \
    --output-dir two_pixel_full3d_adjoint \
    --growth-only \
    --skip-gradient-check
