# Lumerical 3D validation of the 12x12 um TFLN WDM

This folder contains an Ansys Lumerical FDTD v231 translation of the binary
adjoint-refined device. It evaluates 1310 nm and 1550 nm in separate projects.

Physical stack and conventions:

- 300 nm X-cut lithium-niobate film: 150 nm residual slab plus 150 nm ridge.
- 63 degree sidewall angle measured from the wafer plane (27 degrees from vertical).
- The optimized 128x128 binary mask is defined at the etched-layer mid-plane.
- Optic axis is y, so the imported diagonal index is `(n_o, n_e, n_o)`.
- 1 um input/output ridges; outputs are centered at y = +/-1 um.
- 12x12 um design region in a 32x20x4 um 3D FDTD cell.
- 50 nm x/y and 25 nm z override mesh near the TFLN film.
- 400 fs maximum run time (equivalent to the project's Meep `until=120 um/c`).
- Source frequency width is 20% of the center frequency, matching Meep `fwidth=0.2*fcen`.

`run_1310nm.lsf` and `run_1550nm.lsf` create the `.fsp` projects and run them.
The raw total port transmissions are written to `total_power_*.txt`; TE0 mode
expansion is extracted by `extract_mode_results.lsf` after checking the result
names saved by v231.

The imported material is intentionally nondispersive within each single-frequency
run, using the exact per-band bulk tensors from the BEI/Meep comparison. This is
the closest apples-to-apples solver comparison, not a fitted broadband LN model.

## Completed results

| wavelength | desired TE0 | cross-port TE0 | extinction ratio | total desired-port power |
|---|---:|---:|---:|---:|
| 1310 nm -> bottom | 49.76% | 2.28% | 13.38 dB | 52.80% |
| 1550 nm -> top | 59.25% | 4.95% | 10.78 dB | 61.08% |

Both simulations completed successfully. See `summary.json` and `summary.csv` for
full-precision values and the direct comparison against the 2D BEI prediction.
Both jobs ran the full requested 400 fs. Their ending auto-shutoff metrics were
8.89e-5 and 3.14e-5 (target 1e-6), so the residual-field caveat is retained in
the summary; the independent narrowband pre-run differed by less than 0.03
percentage point in total desired-port transmission.

## Top-linewidth cleanup candidate

`best_structure_bin_top150nm_cleaned.npz` is a separate, non-destructive cleanup
candidate for a requested 150 nm minimum ridge-top linewidth. The continuous
mid-plane requirement is 226.43 nm; the 93.75 nm design grid therefore enforces
three pixels (281.25 nm), giving a nominal 204.82 nm top linewidth after the
63-degree sidewall correction. Sub-9-pixel LN islands and air holes were removed.
See `top150nm_island_cleanup_report.json` and `top150nm_island_cleanup.png`.

The quick BEI recheck gives 46.00% desired / 16.51% cross at 1310 nm and 48.24%
desired / 8.42% cross at 1550 nm. This cleaned mask is intended as the starting
point for edge re-optimization; it does not overwrite either completed Lumerical
validation project or the original mask.

## Completed edge optimization

The `edge_optimization` folder contains a completed 20-step, 64-parameter
signed-distance edge optimization. Lumerical BEI FDTD is used in the loop with
an SPSA gradient estimate and the paper-style soft-min margin FOM. Every edge
control is bounded to +/-20 nm, retaining a conservative 164.82 nm ridge-top
linewidth lower bound. The best BEI FOM is 0.42031.

Full-3D validation of the optimized edge gives 36.74% desired / 9.58% cross at
1310 nm and 37.62% desired / 9.65% cross at 1550 nm. This is below the original
unconstrained structure; the 150 nm top-linewidth cleanup and BEI-to-3D mismatch
are therefore material constraints, not hidden by the optimization report. See
`edge_optimization/edge_optimization_summary.json` for the complete comparison.
