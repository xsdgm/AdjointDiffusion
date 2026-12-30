# Hybrid AMZI 4-ch X-cut TFLN WDM — Lumerical 3D FDTD Independent Verification

Evaluates the DRC-repaired, **top-face (`z = +150 nm`)** GDSII layout of the Hybrid `1→2→4` Cascaded AMZI 4-channel X-cut TFLN WDM (`300 nm` film / `150 nm` etch / `150 nm` slab, `70°` sidewall, `0.80 μm` top waveguide width, `R_bend = 35 μm`, `1530 / 1550 / 1570 / 1590 nm`, exact 4-band Zelmon dispersion + `0.2 dB/cm` loss).

## Key Features
- **Zero `shapely` required on Windows**: imports pre-built 8-slice 70°-sidewall GDSII files (`lumerical_slices/<group>/slice_{0..7}.gds`).
- **Broadband dispersive diagonal anisotropic LN**: `LiNbO3_Xcut_Zelmon` (`Sampled 3D data`, `Diagonal`, 31 pts over `1.50–1.62 μm`, `eps_xx=eps_zz=eps_o`, `eps_yy=eps_e`, `0.2 dB/cm` loss).
- **Single reused `.fsp` file** per run (no Save As popups), headless `lumapi.FDTD(hide=True)`.

## Quick Start (Windows PowerShell with Lumerical v241)

1. **Offline self-test** (no Lumerical license needed):
```powershell
python lumerical\wdm4_hybrid_amzi\lumerical_hybrid_amzi_3d_eval.py --mode self-test
```

2. **Recommended on 16–32 GB RAM — Block-level 3D FDTD + Cascade** (`coupler_1x2`, `coupler_2x2` at `25 nm xy`, `stage1/2a/2b` at `50 nm xy`, resumable):
```powershell
python lumerical\wdm4_hybrid_amzi\lumerical_hybrid_amzi_3d_eval.py `
  --mode blocks `
  --lumerical-root "D:\Lumerical\v241"
```

3. **Full-chip monolithic 3D FDTD** (high-RAM workstation, default `60 nm xy, 30 nm z`):
```powershell
python lumerical\wdm4_hybrid_amzi\lumerical_hybrid_amzi_3d_eval.py `
  --mode full-chip `
  --lumerical-root "D:\Lumerical\v241" `
  --full-dx-nm 60 --full-dz-nm 30 --full-sim-time-fs 4200
```

## Outputs
Written under `results\wdm4_hybrid_amzi_300_150_top70_drc220_300\lumerical_eval\`:
- `blocks/`: `{coupler_1x2,coupler_2x2,stage1,stage2a,stage2b}_{result.json,data.npz}`, `lumerical_blocks_result.json`, `lumerical_blocks_spectrum.png`, `lumerical_blocks_fields_z0.png`
- `fullchip/`: `fullchip_{result.json,data.npz}`, `lumerical_fullchip_result.json`, `lumerical_fullchip_spectrum.png`, `lumerical_fullchip_fields_z0.png`
