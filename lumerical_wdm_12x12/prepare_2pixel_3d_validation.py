#!/usr/bin/env python3
"""Prepare a separate Lumerical full-3D validation for the 2-pixel mask."""

from pathlib import Path
import shutil
import sys


HERE = Path(__file__).resolve().parent
DESKTOP = Path("/mnt/c/Users/kylin/Desktop/Lumerical_WDM_12x12_Adjoint400")
OUT = DESKTOP / "two_pixel_3d_validation"
SOURCE = HERE / "best_structure_bin_2pixel_cleaned.npz"

sys.path.insert(0, str(HERE))
import generate_lumerical_inputs as generator


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    generator.ROOT = OUT
    generator.NPZ = SOURCE
    generator.main()

    old_base = "C:/Users/kylin/Desktop/Lumerical_WDM_12x12_Adjoint400/"
    new_base = old_base + "two_pixel_3d_validation/"
    for wavelength_nm in (1310, 1550):
        for prefix in ("run", "extract"):
            source = DESKTOP / f"{prefix}_{wavelength_nm}nm.lsf"
            target = OUT / source.name
            target.write_text(source.read_text().replace(old_base, new_base))
    shutil.copy2(SOURCE, OUT / SOURCE.name)


if __name__ == "__main__":
    main()
