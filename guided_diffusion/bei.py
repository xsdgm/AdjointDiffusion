"""Birefringent effective-index helpers for X-cut TFLN.

The reduced model follows Kim et al., "Inverse-Designed Lithium Niobate
Wavelength Demultiplexer via Birefringent Effective Index Approximation".
Each etched/unetched vertical stack is replaced by the fundamental symmetric
slab TE-mode index for the ordinary and extraordinary material axes.  The two
indices are then used as the in-plane entries of an anisotropic 2-D medium.
"""

from dataclasses import dataclass
import math
from typing import Sequence, Tuple


@dataclass(frozen=True)
class BEIIndices:
    """Effective indices for one wavelength band and two vertical stacks."""

    wavelength_um: float
    structure_ordinary: float
    structure_extraordinary: float
    slab_ordinary: float
    slab_extraordinary: float

    @property
    def structure_epsilon_diag(self) -> Tuple[float, float, float]:
        return (
            self.structure_ordinary**2,
            self.structure_extraordinary**2,
            self.structure_ordinary**2,
        )

    @property
    def slab_epsilon_diag(self) -> Tuple[float, float, float]:
        return (
            self.slab_ordinary**2,
            self.slab_extraordinary**2,
            self.slab_ordinary**2,
        )


def symmetric_slab_te0_neff(
    core_epsilon: float,
    cladding_epsilon: float,
    thickness_um: float,
    wavelength_um: float,
) -> float:
    """Return the fundamental TE index of a symmetric dielectric slab.

    The even-mode equation is ``u*tan(u) = sqrt(V**2-u**2)`` with the half
    thickness convention.  A dependency-free bisection is sufficient because
    the TE0 root is unique on ``0 < u < min(V, pi/2)``.
    """

    core_epsilon = float(core_epsilon)
    cladding_epsilon = float(cladding_epsilon)
    thickness_um = float(thickness_um)
    wavelength_um = float(wavelength_um)
    if core_epsilon <= cladding_epsilon:
        raise ValueError("Slab core epsilon must exceed cladding epsilon.")
    if thickness_um <= 0.0 or wavelength_um <= 0.0:
        raise ValueError("Slab thickness and wavelength must be positive.")

    half_thickness = 0.5 * thickness_um
    k0 = 2.0 * math.pi / wavelength_um
    v_number = (
        k0
        * half_thickness
        * math.sqrt(core_epsilon - cladding_epsilon)
    )

    def residual(u_value: float) -> float:
        w_value = math.sqrt(max(v_number * v_number - u_value * u_value, 0.0))
        return u_value * math.tan(u_value) - w_value

    lower = 0.0
    upper = min(v_number, 0.5 * math.pi) * (1.0 - 1.0e-12)
    for _ in range(100):
        midpoint = 0.5 * (lower + upper)
        if residual(midpoint) > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    u_root = 0.5 * (lower + upper)
    neff_squared = core_epsilon - (u_root / (k0 * half_thickness)) ** 2
    return math.sqrt(max(neff_squared, cladding_epsilon))


def symmetric_slab_tm0_neff(
    core_epsilon: float,
    cladding_epsilon: float,
    thickness_um: float,
    wavelength_um: float,
) -> float:
    """Return the fundamental TM index of a symmetric dielectric slab.

    For an electric field normal to the slab interfaces (out-of-plane Ez), the
    even-mode equation is ``u*tan(u) = (eps_core/eps_clad)*sqrt(V**2-u**2)``
    with the half-thickness convention and a unique root on
    ``0 < u < min(V, pi/2)``.
    """

    core_epsilon = float(core_epsilon)
    cladding_epsilon = float(cladding_epsilon)
    thickness_um = float(thickness_um)
    wavelength_um = float(wavelength_um)
    if core_epsilon <= cladding_epsilon:
        raise ValueError("Slab core epsilon must exceed cladding epsilon.")
    if thickness_um <= 0.0 or wavelength_um <= 0.0:
        raise ValueError("Slab thickness and wavelength must be positive.")

    half_thickness = 0.5 * thickness_um
    k0 = 2.0 * math.pi / wavelength_um
    v_number = (
        k0
        * half_thickness
        * math.sqrt(core_epsilon - cladding_epsilon)
    )
    eps_ratio = core_epsilon / cladding_epsilon

    def residual(u_value: float) -> float:
        w_value = math.sqrt(max(v_number * v_number - u_value * u_value, 0.0))
        return u_value * math.tan(u_value) - eps_ratio * w_value

    lower = 0.0
    upper = min(v_number, 0.5 * math.pi) * (1.0 - 1.0e-12)
    for _ in range(100):
        midpoint = 0.5 * (lower + upper)
        if residual(midpoint) > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    u_root = 0.5 * (lower + upper)
    neff_squared = core_epsilon - (u_root / (k0 * half_thickness)) ** 2
    return math.sqrt(max(neff_squared, cladding_epsilon))


def extract_axis_aligned_2d_effective_epsilons(
    wavelength_um: float,
    bulk_epsilon_diag: Sequence[float],
    cladding_epsilon: float,
    film_thickness_um: float,
    slab_thickness_um: float,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Extract 2-D ridge and slab diagonal epsilons for TE (Ex,Ey) and TM (Ez).

    In 2-D Meep simulations with ``two_dimensional_te_in_plane=True``, the
    quasi-TE branch (``mp.EVEN_Z``) samples only ``(eps_x, eps_y)`` while the
    quasi-TM branch (``mp.ODD_Z``) samples only ``eps_z``.  Mapping ``(x, y)``
    with the symmetric slab TE0 solver and ``z`` with the symmetric slab TM0
    solver provides a single self-consistent anisotropic 2-D medium for both
    polarizations on any axis-aligned crystal orientation.
    """

    eps_x, eps_y, eps_z = (float(v) for v in bulk_epsilon_diag)
    structure_diag = (
        symmetric_slab_te0_neff(eps_x, cladding_epsilon, film_thickness_um, wavelength_um) ** 2,
        symmetric_slab_te0_neff(eps_y, cladding_epsilon, film_thickness_um, wavelength_um) ** 2,
        symmetric_slab_tm0_neff(eps_z, cladding_epsilon, film_thickness_um, wavelength_um) ** 2,
    )
    slab_diag = (
        symmetric_slab_te0_neff(eps_x, cladding_epsilon, slab_thickness_um, wavelength_um) ** 2,
        symmetric_slab_te0_neff(eps_y, cladding_epsilon, slab_thickness_um, wavelength_um) ** 2,
        symmetric_slab_tm0_neff(eps_z, cladding_epsilon, slab_thickness_um, wavelength_um) ** 2,
    )
    return structure_diag, slab_diag


def extract_birefringent_effective_indices(
    wavelength_um: float,
    ordinary_epsilon: float,
    extraordinary_epsilon: float,
    cladding_epsilon: float,
    film_thickness_um: float,
    slab_thickness_um: float,
) -> BEIIndices:
    """Extract ordinary/extraordinary indices for ridge and residual slab."""

    common = (cladding_epsilon, wavelength_um)
    return BEIIndices(
        wavelength_um=float(wavelength_um),
        structure_ordinary=symmetric_slab_te0_neff(
            ordinary_epsilon, common[0], film_thickness_um, common[1]
        ),
        structure_extraordinary=symmetric_slab_te0_neff(
            extraordinary_epsilon, common[0], film_thickness_um, common[1]
        ),
        slab_ordinary=symmetric_slab_te0_neff(
            ordinary_epsilon, common[0], slab_thickness_um, common[1]
        ),
        slab_extraordinary=symmetric_slab_te0_neff(
            extraordinary_epsilon, common[0], slab_thickness_um, common[1]
        ),
    )


def nearest_band_index(wavelength_um: float, band_wavelengths_um: Sequence[float]) -> int:
    """Select the paper-style nondispersive tensor for the nearest band."""

    if not band_wavelengths_um:
        raise ValueError("At least one BEI band wavelength is required.")
    wavelength_um = float(wavelength_um)
    return min(
        range(len(band_wavelengths_um)),
        key=lambda index: abs(wavelength_um - float(band_wavelengths_um[index])),
    )


def midplane_minimum_length_um(
    minimum_surface_length_um: float,
    etch_depth_um: float,
    sidewall_angle_from_horizontal_deg: float,
) -> float:
    """Convert a limiting-surface design rule to the etched-region mid-plane.

    This implements Eq. (18) of the paper: ``X_mid = X + T*cot(theta)``.
    ``theta`` is measured from the horizontal wafer plane.
    """

    theta = math.radians(float(sidewall_angle_from_horizontal_deg))
    if not 0.0 < theta < 0.5 * math.pi:
        raise ValueError("Sidewall angle from horizontal must lie between 0 and 90 degrees.")
    if minimum_surface_length_um < 0.0 or etch_depth_um < 0.0:
        raise ValueError("Minimum length and etch depth must be non-negative.")
    return float(minimum_surface_length_um) + float(etch_depth_um) / math.tan(theta)
