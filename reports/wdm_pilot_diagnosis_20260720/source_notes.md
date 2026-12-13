# WDM pilot diagnosis source notes

Audience: technical. Snapshot: 2026-07-20 19:41 CST.

## Report spine

- Question: why did the five-step WDM pilot appear to regress, and what should be changed?
- Decision: fix the gate, hold objective parameters constant, extend to step 10, and only then decide on the remaining 90 steps.
- Baseline: post-warm-up steps 2–3; comparison: recent steps 4–5.
- Success: both overall FOM and worst wavelength-margin recent medians are no lower than their early guided-window medians.
- Caveat: five completed steps cannot establish long-run convergence or causality.

## Chart contract

- Section: branch finding.
- Question: which wavelength branch explains the five-step movement?
- Takeaway: long wavelength improves while short wavelength remains the bottleneck; the post-step-2 trajectory is recovering.
- Family/type: comparison / grouped vertical bar.
- Rows: 15 long-form rows = 5 discrete steps × 3 same-unit FOM series.
- Fields: step, series, value; audit fields worst_margin, throughput_bonus, short_branch_weight.
- Palette: relaxed categorical, capped at three roots; legend plus grouped position provides non-color distinction.
- Surface: native chart in the canonical portable HTML report.
- Omitted line chart: five points are too sparse to imply a continuous trend honestly.

## Validation record

- `python -m unittest discover -s tests -v`: 3 tests passed.
- `python -m py_compile`: watcher, simulation, diffusion, and test modules passed.
- `bash -n run_tfln_wdm_6x6_taper_strict_margin_100step.sh`: passed.
- Soft-min central finite-difference absolute errors: 7.2e-12 and 4.3e-12.
- Current five-row gate recomputation: FOM window delta +0.000511254483747; worst-margin window delta +0.00137411199648; pass.

## Required-structure mapping

- Technical summary: `technical_summary`.
- Key findings with visual evidence: `branch_finding` + `step_branch_comparison`.
- Scope/data/definitions: `scope_definitions` + `step_detail`.
- Methodology: `methodology`.
- Model/validation detail: `objective_validation`.
- Limitations and robustness: `limitations`.
- Recommended next steps: `recommendation`.
- Further questions: `further_questions`.
