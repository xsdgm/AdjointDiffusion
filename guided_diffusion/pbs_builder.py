import os

import numpy as np
from scipy.ndimage import distance_transform_edt
try:
    from skimage.transform import resize as _skimage_resize
except ImportError:
    _skimage_resize = None


def _resize_array(arr, target_shape, *, order=1, anti_aliasing=True, preserve_range=True):
    target_shape = tuple(target_shape)
    if tuple(arr.shape) == target_shape:
        return arr
    if _skimage_resize is not None:
        return _skimage_resize(
            arr,
            target_shape,
            order=order,
            anti_aliasing=anti_aliasing,
            preserve_range=preserve_range,
        )
    from scipy.ndimage import zoom

    factors = tuple(t / float(s) for t, s in zip(target_shape, arr.shape))
    return zoom(arr, factors, order=order)

from .bei import (
    extract_axis_aligned_2d_effective_epsilons,
    extract_birefringent_effective_indices,
    nearest_band_index,
)
from .pbs_platform import get_pbs_platform_config


def _vec3(mp, x=0.0, y=0.0, z=0.0):
    return mp.Vector3(x, y, z)


def wavelength_um_from_fcen(fcen):
    return 1.0 / float(fcen)


def index_with_linear_dispersion(index_ref, slope, wavelength_um, ref_wavelength_um):
    return float(index_ref + slope * (wavelength_um - ref_wavelength_um))


def db_per_cm_to_d_conductivity(loss_db_per_cm, wavelength_um, index_real):
    if loss_db_per_cm <= 0:
        return 0.0
    alpha_np_per_um = loss_db_per_cm * np.log(10.0) / (20.0 * 1.0e4)
    kappa = alpha_np_per_um * wavelength_um / (2.0 * np.pi)
    return float((4.0 * np.pi * index_real * kappa) / max(wavelength_um, 1e-12))


def normalize_vector(vec):
    arr = np.asarray(vec, dtype=float)
    norm = np.linalg.norm(arr)
    if norm <= 1e-12:
        raise ValueError("Optic axis must have non-zero norm.")
    return arr / norm


def get_optic_axis(cfg):
    if cfg.optic_axis is not None:
        return normalize_vector(cfg.optic_axis)
    cut = (cfg.crystal_cut or "z-cut").lower()
    if cut == "x-cut":
        return np.array([1.0, 0.0, 0.0], dtype=float)
    if cut == "y-cut":
        return np.array([0.0, 1.0, 0.0], dtype=float)
    return np.array([0.0, 0.0, 1.0], dtype=float)


def uniaxial_epsilon_tensor(no, ne, optic_axis):
    optic_axis = normalize_vector(optic_axis)
    base = (no ** 2) * np.eye(3)
    delta = (ne ** 2 - no ** 2) * np.outer(optic_axis, optic_axis)
    return base + delta


def tensor_to_meep_vectors(mp, tensor):
    tensor = np.asarray(tensor, dtype=float)
    diag = _vec3(mp, tensor[0, 0], tensor[1, 1], tensor[2, 2])
    offdiag = _vec3(mp, tensor[0, 1], tensor[0, 2], tensor[1, 2])
    return diag, offdiag


def conductivity_tensor(loss):
    if loss <= 0:
        return np.zeros((3, 3), dtype=float)
    return np.eye(3) * float(loss)


def get_objective_wavelengths(cfg):
    wavelengths = cfg.objective_wavelengths_um or (cfg.wavelength_um,)
    weights = cfg.objective_wavelength_weights or tuple(1.0 for _ in wavelengths)
    if len(wavelengths) != len(weights):
        raise ValueError(
            "objective_wavelengths_um and objective_wavelength_weights must have the same length."
        )
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return tuple(float(w) for w in wavelengths), tuple(float(w) for w in weights)


def get_tfln_material_model(cfg, wavelength_um):
    no = index_with_linear_dispersion(
        cfg.ordinary_index_ref,
        cfg.ordinary_dispersion_slope,
        wavelength_um,
        cfg.dispersion_ref_wavelength_um,
    )
    ne = index_with_linear_dispersion(
        cfg.extraordinary_index_ref,
        cfg.extraordinary_dispersion_slope,
        wavelength_um,
        cfg.dispersion_ref_wavelength_um,
    )
    clad = index_with_linear_dispersion(
        cfg.cladding_index_ref or cfg.cladding_index,
        cfg.cladding_dispersion_slope,
        wavelength_um,
        cfg.dispersion_ref_wavelength_um,
    )
    return no, ne, clad


def get_bei_effective_indices(cfg, wavelength_um):
    """Return the BEI indices for the nearest configured wavelength band."""

    bands = cfg.bei_band_wavelengths_um or ()
    ordinary = cfg.bei_ordinary_epsilon or ()
    extraordinary = cfg.bei_extraordinary_epsilon or ()
    if not (len(bands) == len(ordinary) == len(extraordinary) and bands):
        raise ValueError(
            f"Platform '{cfg.name}' has inconsistent BEI wavelength/material tables."
        )
    if cfg.bei_cladding_epsilon is None:
        raise ValueError(f"Platform '{cfg.name}' must define bei_cladding_epsilon.")
    if cfg.film_thickness_um <= 0.0 or cfg.slab_thickness_um <= 0.0:
        raise ValueError(
            f"Platform '{cfg.name}' needs positive film and residual-slab thicknesses."
        )
    band = nearest_band_index(wavelength_um, bands)
    return extract_birefringent_effective_indices(
        wavelength_um=bands[band],
        ordinary_epsilon=ordinary[band],
        extraordinary_epsilon=extraordinary[band],
        cladding_epsilon=cfg.bei_cladding_epsilon,
        film_thickness_um=cfg.film_thickness_um,
        slab_thickness_um=cfg.slab_thickness_um,
    )


def get_banded_bulk_permittivities(cfg, wavelength_um):
    """Return ordinary/extraordinary bulk epsilon for the nearest BEI band."""

    bands = cfg.bei_band_wavelengths_um or ()
    ordinary = cfg.bei_ordinary_epsilon or ()
    extraordinary = cfg.bei_extraordinary_epsilon or ()
    if not (len(bands) == len(ordinary) == len(extraordinary) and bands):
        raise ValueError(
            f"Platform '{cfg.name}' has inconsistent banded bulk material tables."
        )
    band = nearest_band_index(wavelength_um, bands)
    return float(ordinary[band]), float(extraordinary[band])


def create_pbs_mediums(mp, cfg, fcen):
    wavelength_um = wavelength_um_from_fcen(fcen)
    if getattr(cfg, "effective_index_2d_enabled", False):
        if cfg.simulation_dim != 2:
            raise ValueError(
                f"2-D effective-index platform '{cfg.name}' must use a two-dimensional simulation."
            )
        if cfg.film_thickness_um <= 0.0 or cfg.slab_thickness_um <= 0.0:
            raise ValueError(
                f"Platform '{cfg.name}' needs positive film and residual-slab thicknesses."
            )
        if cfg.ordinary_index_ref is not None and cfg.extraordinary_index_ref is not None:
            no, ne, clad = get_tfln_material_model(cfg, wavelength_um)
            epsilon_tensor = uniaxial_epsilon_tensor(no, ne, get_optic_axis(cfg))
        else:
            core_index = float(cfg.core_index)
            clad = float(cfg.cladding_index)
            epsilon_tensor = np.diag([core_index**2, core_index**2, core_index**2])
        off_diag = epsilon_tensor - np.diag(np.diag(epsilon_tensor))
        if np.max(np.abs(off_diag)) > 1e-12:
            raise ValueError(
                f"Platform '{cfg.name}' optic_axis must be aligned with a coordinate axis "
                "for 2-D TE/TM effective-index reduction."
            )
        struct_eps_diag, slab_eps_diag = extract_axis_aligned_2d_effective_epsilons(
            wavelength_um=wavelength_um,
            bulk_epsilon_diag=np.diag(epsilon_tensor),
            cladding_epsilon=clad**2,
            film_thickness_um=cfg.film_thickness_um,
            slab_thickness_um=cfg.slab_thickness_um,
        )
        structure = mp.Medium(epsilon_diag=_vec3(mp, *struct_eps_diag))
        residual_slab = mp.Medium(epsilon_diag=_vec3(mp, *slab_eps_diag))
        return structure, residual_slab, residual_slab
    if cfg.bei_enabled:
        if cfg.simulation_dim != 2:
            raise ValueError(
                f"BEI platform '{cfg.name}' must use a two-dimensional simulation."
            )
        indices = get_bei_effective_indices(cfg, wavelength_um)
        structure = mp.Medium(
            epsilon_diag=_vec3(mp, *indices.structure_epsilon_diag)
        )
        residual_slab = mp.Medium(
            epsilon_diag=_vec3(mp, *indices.slab_epsilon_diag)
        )
        # In the reduced problem the residual slab fills the 2-D background and
        # is also the low-material endpoint of the topology MaterialGrid.
        return structure, residual_slab, residual_slab
    if cfg.banded_bulk_material_enabled:
        if cfg.simulation_dim != 3:
            raise ValueError(
                f"Banded bulk platform '{cfg.name}' must be three-dimensional."
            )
        ordinary_epsilon, extraordinary_epsilon = (
            get_banded_bulk_permittivities(cfg, wavelength_um)
        )
        no = float(np.sqrt(ordinary_epsilon))
        ne = float(np.sqrt(extraordinary_epsilon))
        epsilon_tensor = uniaxial_epsilon_tensor(no, ne, get_optic_axis(cfg))
        eps_diag, eps_offdiag = tensor_to_meep_vectors(mp, epsilon_tensor)
        loss = db_per_cm_to_d_conductivity(
            cfg.loss_db_per_cm, wavelength_um, no
        )
        sigma_diag, sigma_offdiag = tensor_to_meep_vectors(
            mp, conductivity_tensor(loss)
        )
        core = mp.Medium(
            epsilon_diag=eps_diag,
            epsilon_offdiag=eps_offdiag,
            D_conductivity_diag=sigma_diag,
            D_conductivity_offdiag=sigma_offdiag,
        )
        if cfg.bei_cladding_epsilon is None:
            raise ValueError(
                f"Platform '{cfg.name}' must define bei_cladding_epsilon."
            )
        cladding = mp.Medium(index=float(np.sqrt(cfg.bei_cladding_epsilon)))
        return core, cladding, cladding
    if cfg.simulation_dim == 3 and cfg.ordinary_index_ref is not None and cfg.extraordinary_index_ref is not None:
        no, ne, clad = get_tfln_material_model(cfg, wavelength_um)
        loss = db_per_cm_to_d_conductivity(cfg.loss_db_per_cm, wavelength_um, no)
        epsilon_tensor = uniaxial_epsilon_tensor(no, ne, get_optic_axis(cfg))
        eps_diag, eps_offdiag = tensor_to_meep_vectors(mp, epsilon_tensor)
        sigma_diag, sigma_offdiag = tensor_to_meep_vectors(mp, conductivity_tensor(loss))
        core = mp.Medium(
            epsilon_diag=eps_diag,
            epsilon_offdiag=eps_offdiag,
            D_conductivity_diag=sigma_diag,
            D_conductivity_offdiag=sigma_offdiag,
        )
        top_cladding = mp.Medium(index=clad)
        bottom_cladding = mp.Medium(index=clad)
        return core, top_cladding, bottom_cladding
    if cfg.meep_material_name:
        try:
            meep_materials = __import__("meep.materials", fromlist=[cfg.meep_material_name])
            core = getattr(meep_materials, cfg.meep_material_name)
            clad = index_with_linear_dispersion(
                cfg.cladding_index_ref or cfg.cladding_index,
                cfg.cladding_dispersion_slope,
                wavelength_um,
                cfg.dispersion_ref_wavelength_um,
            )
            top_cladding = mp.Medium(index=clad)
            bottom_cladding = mp.Medium(index=clad)
            return core, top_cladding, bottom_cladding
        except Exception:
            pass
    if cfg.core_epsilon_diag is not None:
        core = mp.Medium(epsilon_diag=_vec3(mp, *cfg.core_epsilon_diag))
    else:
        core = mp.Medium(index=cfg.core_index)
    cladding = mp.Medium(index=cfg.cladding_index)
    return core, cladding, cladding


def get_pbs_mode_parity(mp, cfg, pol):
    if cfg.simulation_dim == 2:
        if cfg.two_dimensional_te_in_plane:
            # Ex/Ey/Hz branch used by the paper's X-cut BEI formulation.
            return mp.EVEN_Z if pol == "TE" else mp.ODD_Z
        return mp.ODD_Z if pol == "TE" else mp.EVEN_Z
    # 3D thin-film (e.g. TFLN) ridge/rib waveguides are NOT mirror-symmetric in z:
    # the slab sits in the lower half and the etched ridge in the upper half, so
    # eps(x, y, z) != eps(x, y, -z). Imposing a z-parity (ODD_Z/EVEN_Z) forces the
    # mode solver onto a fictitious z-symmetric mode that the device does not
    # actually support, which manufactured the bogus "TM->bottom" splitting. Use
    # the in-plane y-symmetry (the waveguides are y-symmetric about their own
    # center) -- but the TE-like fundamental (dominant Ey) is ODD under y->-y while
    # the TM-like fundamental (dominant Ez) is EVEN. Forcing EVEN_Y for BOTH
    # excluded the guided TE0 (it is ODD_Y), so select_pol_band fell back to a TE
    # *radiation* mode (n_eff < cladding) and TE transmission collapsed to ~0.
    if pol == "TE":
        return getattr(mp, "ODD_Y", 0)
    return getattr(mp, "EVEN_Y", 0)


def get_pbs_dominant_component(mp, cfg, pol):
    field_name = cfg.dominant_field_te if pol == "TE" else cfg.dominant_field_tm
    return getattr(mp, field_name)


# Cache of resolved eigenmode band indices. The waveguide cross-sections at the
# source/monitor planes lie outside the design region, so the band index for a
# given polarization is structure-independent and can be reused across all
# diffusion/adjoint steps. The aperture and parity are part of the key because
# both can change MPB band ordering even at the same physical plane.
_PBS_BAND_CACHE = {}


def _mode_pol_fraction(mp, mode, cfg, volume, pol, n_samples=11):
    """Fraction of transverse E-field power in the desired polarization.

    Propagation is along x, so the transverse E components are Ey (quasi-TE) and
    Ez (quasi-TM). Returns |E_desired|^2 / (|Ey|^2 + |Ez|^2) integrated (sampled)
    over the mode cross-section.
    """
    cy = float(volume.center.y)
    cz = float(volume.center.z)
    sy = float(volume.size.y)
    sz = float(volume.size.z) if float(volume.size.z) > 0 else float(cfg.monitor_span_z)
    x = float(volume.center.x)
    ys = np.linspace(cy - 0.5 * sy, cy + 0.5 * sy, n_samples)
    zs = np.linspace(cz - 0.5 * sz, cz + 0.5 * sz, max(n_samples, 3))
    ey2 = 0.0
    ez2 = 0.0
    for y in ys:
        for z in zs:
            pt = mp.Vector3(x, y, z)
            ey2 += abs(mode.amplitude(pt, mp.Ey)) ** 2
            ez2 += abs(mode.amplitude(pt, mp.Ez)) ** 2
    total = ey2 + ez2 + 1e-300
    return (ey2 if pol == "TE" else ez2) / total


def _pbs_band_cache_key(cfg, fcen, volume, pol, parity, max_bands=8):
    return (
        cfg.name,
        round(float(get_resolution(cfg)), 4),
        round(float(fcen), 6),
        round(float(volume.center.x), 4),
        round(float(volume.center.y), 4),
        round(float(volume.center.z), 4),
        round(float(volume.size.x), 4),
        round(float(volume.size.y), 4),
        round(float(volume.size.z), 4),
        pol,
        int(parity),
        int(max_bands),
    )


def select_pol_band(mp, sim, cfg, fcen, volume, pol, parity, max_bands=8):
    """Resolve the eigenmode band index for the requested polarization.

    For z-asymmetric 3D waveguides the modes carry no z-parity, so TE/TM cannot be
    separated by parity. Instead we scan bands in order of decreasing effective
    index and return the first whose transverse field is dominated (>50%) by the
    desired component -- i.e. the fundamental mode of that polarization. For 2D
    runs the legacy z-parity already isolates the polarization, so band 1 is used.
    """
    if cfg.simulation_dim != 3:
        return 1

    key = _pbs_band_cache_key(cfg, fcen, volume, pol, parity, max_bands=max_bands)
    if key in _PBS_BAND_CACHE:
        return _PBS_BAND_CACHE[key]

    # get_eigenmode requires the fields/structure to be initialized.
    if getattr(sim, "fields", None) is None:
        sim.init_sim()

    kpoint = _vec3(mp, cfg.kpoint_x, 0, 0)
    chosen = None
    for band in range(1, max_bands + 1):
        try:
            mode = sim.get_eigenmode(fcen, mp.X, volume, band, kpoint, parity=parity)
        except Exception:
            break
        if _mode_pol_fraction(mp, mode, cfg, volume, pol) > 0.5:
            chosen = band
            break

    if chosen is None:
        print(
            f"[pbs] WARNING: no {pol}-dominant band found at "
            f"(x={float(volume.center.x):.2f}, y={float(volume.center.y):.2f}) "
            f"for platform '{cfg.name}'; falling back to band 1."
        )
        chosen = 1

    _PBS_BAND_CACHE[key] = chosen
    return chosen


def get_design_size_xy_um(cfg):
    """Return nominal propagation/transverse design sizes in microns."""
    size_x = getattr(cfg, "design_region_size_x_um", None)
    size_y = getattr(cfg, "design_region_size_y_um", None)
    return (
        float(cfg.design_region_size_um if size_x is None else size_x),
        float(cfg.design_region_size_um if size_y is None else size_y),
    )


def get_design_pixel_sizes_um(cfg):
    size_x, size_y = get_design_size_xy_um(cfg)
    return size_x / cfg.grid_nx, size_y / cfg.grid_ny


def get_design_flare_margin_px(cfg):
    """Extra MaterialGrid cells added on each lateral side of the design region so
    that features touching the nominal boundary can flare OUTWARD at the ridge
    base (70deg sidewall) instead of being clipped at the grid edge.

    The diffusion design (grid_nx x grid_ny) is placed in the centre; the margin
    ring is the room the base flare extends into, so the design-region edge tapers
    exactly like the waveguide Prism. Zero for 2D / untapered / single-z-layer
    cases (no z-dependent flare there).
    """
    if cfg.simulation_dim != 3 or cfg.grid_nz <= 1 or cfg.sidewall_angle_deg <= 0.0:
        return 0
    pixel_um = min(get_design_pixel_sizes_um(cfg))
    max_bias_um = cfg.design_region_thickness_um * np.tan(np.deg2rad(cfg.sidewall_angle_deg))
    return int(np.ceil(max_bias_um / max(pixel_um, 1e-12)))


def get_sim_design_grid(cfg):
    """MaterialGrid dimensions actually built in Meep = diffusion grid + 2*margin."""
    m = get_design_flare_margin_px(cfg)
    return cfg.grid_nx + 2 * m, cfg.grid_ny + 2 * m, cfg.grid_nz


def get_design_extents_um(cfg):
    """Propagation/transverse sizes of the margin-padded design volume."""
    m = get_design_flare_margin_px(cfg)
    size_x, size_y = get_design_size_xy_um(cfg)
    dx, dy = get_design_pixel_sizes_um(cfg)
    extent_x = size_x + 2 * m * dx
    extent_y = size_y + 2 * m * dy
    if getattr(cfg, "snap_padded_design_extent_to_fdtd_grid", False):
        resolution = float(get_resolution(cfg))
        if resolution <= 0.0:
            raise ValueError(f"FDTD resolution must be positive, got {resolution}")
        extent_x = round(extent_x * resolution) / resolution
        extent_y = round(extent_y * resolution) / resolution
    return float(extent_x), float(extent_y)


def make_design_grid(mp, cfg):
    nx, ny, nz = get_sim_design_grid(cfg)
    if cfg.simulation_dim == 3:
        return _vec3(mp, nx, ny, nz)
    return _vec3(mp, nx, ny)


def get_design_pixel_size_um(cfg):
    return get_design_pixel_sizes_um(cfg)[1]


def get_design_pixel_centers(cfg):
    pixel_size_um = get_design_pixel_size_um(cfg)
    half_size_um = 0.5 * get_design_size_xy_um(cfg)[1]
    return np.linspace(
        -half_size_um + 0.5 * pixel_size_um,
        half_size_um - 0.5 * pixel_size_um,
        cfg.grid_ny,
    )


def get_design_pixel_boundaries(cfg):
    pixel_size_um = get_design_pixel_size_um(cfg)
    half_size_um = 0.5 * get_design_size_xy_um(cfg)[1]
    return np.linspace(-half_size_um, half_size_um, cfg.grid_ny + 1)


def snap_coordinate_to_design_grid(value, cfg, location="center"):
    candidates = (
        get_design_pixel_centers(cfg)
        if location == "center"
        else get_design_pixel_boundaries(cfg)
    )
    candidates = np.asarray(candidates, dtype=float)
    return float(candidates[np.argmin(np.abs(candidates - value))])


def snap_length_to_design_pixels(length_um, cfg, center_location):
    pixel_size_um = get_design_pixel_size_um(cfg)
    pixel_count = max(int(round(length_um / pixel_size_um)), 1)

    # If the waveguide/monitor center sits on a pixel center, odd pixel counts
    # keep the edges on pixel boundaries. If it sits on a pixel boundary,
    # even pixel counts do the same.
    if center_location == "center" and pixel_count % 2 == 0:
        lower = max(pixel_count - 1, 1)
        upper = pixel_count + 1
        pixel_count = lower if abs(lower * pixel_size_um - length_um) <= abs(upper * pixel_size_um - length_um) else upper
    if center_location == "boundary" and pixel_count % 2 == 1:
        lower = max(pixel_count - 1, 2)
        upper = pixel_count + 1
        pixel_count = lower if abs(lower * pixel_size_um - length_um) <= abs(upper * pixel_size_um - length_um) else upper

    return float(pixel_count * pixel_size_um)


def get_transverse_port_layout(cfg):
    output_interface_width = getattr(cfg, "output_interface_width_um", None)
    output_top_interface_width = getattr(
        cfg, "output_top_interface_width_um", None
    )
    output_bottom_interface_width = getattr(
        cfg, "output_bottom_interface_width_um", None
    )
    output_top_width = getattr(cfg, "output_top_wg_width_um", None)
    output_bottom_width = getattr(cfg, "output_bottom_wg_width_um", None)
    output_top_monitor_span = getattr(cfg, "monitor_span_y_out_top_um", None)
    output_bottom_monitor_span = getattr(cfg, "monitor_span_y_out_bottom_um", None)
    layout = {
        "source_span_y": float(cfg.source_span_y),
        "input_center_y": 0.0,
        "input_width_y": float(cfg.input_wg_width),
        "input_monitor_span_y": float(cfg.monitor_span_y_in),
        "output_center_y": float(cfg.output_offset_y),
        "output_width_y": float(cfg.output_wg_width),
        "output_top_width_y": float(
            cfg.output_wg_width if output_top_width is None else output_top_width
        ),
        "output_bottom_width_y": float(
            cfg.output_wg_width
            if output_bottom_width is None
            else output_bottom_width
        ),
        "output_interface_width_y": float(
            cfg.output_wg_width
            if output_interface_width is None
            else output_interface_width
        ),
        "output_top_interface_width_y": float(
            (
                cfg.output_wg_width
                if output_interface_width is None
                else output_interface_width
            )
            if output_top_interface_width is None
            else output_top_interface_width
        ),
        "output_bottom_interface_width_y": float(
            (
                cfg.output_wg_width
                if output_interface_width is None
                else output_interface_width
            )
            if output_bottom_interface_width is None
            else output_bottom_interface_width
        ),
        "output_monitor_span_y": float(cfg.monitor_span_y_out),
        "output_top_monitor_span_y": float(
            cfg.monitor_span_y_out
            if output_top_monitor_span is None
            else output_top_monitor_span
        ),
        "output_bottom_monitor_span_y": float(
            cfg.monitor_span_y_out
            if output_bottom_monitor_span is None
            else output_bottom_monitor_span
        ),
    }
    if not cfg.align_waveguides_to_pixels:
        return layout

    layout["source_span_y"] = snap_length_to_design_pixels(
        cfg.source_span_y, cfg, center_location="boundary"
    )
    layout["input_width_y"] = snap_length_to_design_pixels(
        cfg.input_wg_width, cfg, center_location="boundary"
    )
    layout["input_monitor_span_y"] = snap_length_to_design_pixels(
        cfg.monitor_span_y_in, cfg, center_location="boundary"
    )
    layout["output_center_y"] = snap_coordinate_to_design_grid(
        cfg.output_offset_y, cfg, location="center"
    )
    layout["output_width_y"] = snap_length_to_design_pixels(
        cfg.output_wg_width, cfg, center_location="center"
    )
    layout["output_top_width_y"] = snap_length_to_design_pixels(
        layout["output_top_width_y"], cfg, center_location="center"
    )
    layout["output_bottom_width_y"] = snap_length_to_design_pixels(
        layout["output_bottom_width_y"], cfg, center_location="center"
    )
    layout["output_interface_width_y"] = snap_length_to_design_pixels(
        layout["output_interface_width_y"], cfg, center_location="center"
    )
    layout["output_top_interface_width_y"] = snap_length_to_design_pixels(
        layout["output_top_interface_width_y"], cfg, center_location="center"
    )
    layout["output_bottom_interface_width_y"] = snap_length_to_design_pixels(
        layout["output_bottom_interface_width_y"], cfg, center_location="center"
    )
    layout["output_monitor_span_y"] = snap_length_to_design_pixels(
        cfg.monitor_span_y_out, cfg, center_location="center"
    )
    layout["output_top_monitor_span_y"] = snap_length_to_design_pixels(
        layout["output_top_monitor_span_y"], cfg, center_location="center"
    )
    layout["output_bottom_monitor_span_y"] = snap_length_to_design_pixels(
        layout["output_bottom_monitor_span_y"], cfg, center_location="center"
    )
    return layout


def get_output_port_specs(cfg):
    """Return output port geometry specs for 1-, 2-, or multi-port layouts.

    Preserves the exact legacy 1-port (offset_y == 0) and 2-port (+/-offset_y)
    specifications when ``cfg.output_port_ys_um`` is ``None``.
    """
    layout = get_transverse_port_layout(cfg)
    port_ys = getattr(cfg, "output_port_ys_um", None)
    if port_ys is None:
        y_offset = layout["output_center_y"]
        specs = [
            {
                "center_y": y_offset,
                "width_y": layout["output_top_width_y"],
                "interface_width_y": layout["output_top_interface_width_y"],
                "monitor_span_y": layout["output_top_monitor_span_y"],
            }
        ]
        if abs(y_offset) > 1e-12:
            specs.append(
                {
                    "center_y": -y_offset,
                    "width_y": layout["output_bottom_width_y"],
                    "interface_width_y": layout["output_bottom_interface_width_y"],
                    "monitor_span_y": layout["output_bottom_monitor_span_y"],
                }
            )
        return specs

    spans = getattr(cfg, "output_port_monitor_spans_y_um", None)
    if spans is not None and len(spans) != len(port_ys):
        raise ValueError(
            f"Platform '{cfg.name}' output_port_monitor_spans_y_um length "
            f"({len(spans)}) must match output_port_ys_um length ({len(port_ys)})."
        )
    specs = []
    for idx, raw_y in enumerate(port_ys):
        center_y = (
            snap_coordinate_to_design_grid(raw_y, cfg, location="center")
            if cfg.align_waveguides_to_pixels
            else float(raw_y)
        )
        monitor_span_y = (
            layout["output_monitor_span_y"]
            if spans is None
            else (
                snap_length_to_design_pixels(spans[idx], cfg, center_location="center")
                if cfg.align_waveguides_to_pixels
                else float(spans[idx])
            )
        )
        specs.append(
            {
                "center_y": float(center_y),
                "width_y": float(layout["output_width_y"]),
                "interface_width_y": float(layout["output_interface_width_y"]),
                "monitor_span_y": float(monitor_span_y),
            }
        )
    return specs


def flatten_design_weights(struct, cfg):
    struct = apply_fixed_port_mask(struct, cfg)
    if cfg.simulation_dim == 3:
        return build_3d_process_weights(struct, cfg).flatten()
    struct = resize_structure_to_design_grid(struct, cfg)
    return struct.flatten()


def resize_structure_to_design_grid(struct, cfg):
    struct = np.asarray(struct, dtype=float)
    struct = np.squeeze(struct)
    if struct.shape == (cfg.grid_nx, cfg.grid_ny):
        return np.clip(struct, 0.0, 1.0)
    return np.clip(
        _resize_array(
            struct,
            (cfg.grid_nx, cfg.grid_ny),
            order=1,
            anti_aliasing=True,
            preserve_range=True,
        ),
        0.0,
        1.0,
    )


def get_fixed_port_mask(cfg):
    """Return design pixels occupied by fixed input/output lead-in ridges.

    Axis 0 is propagation x and axis 1 is transverse y, matching the Meep
    MaterialGrid dimensions. Pixel-centre coordinates make the mask symmetric
    for the even 64x64 diffusion grid and consistent with the port layout.
    """
    mask = np.zeros((cfg.grid_nx, cfg.grid_ny), dtype=bool)
    extension_um = float(getattr(cfg, "fixed_port_extension_um", 0.0))
    if extension_um > 0.0:
        size_x, size_y = get_design_size_xy_um(cfg)
        dx, dy = get_design_pixel_sizes_um(cfg)
        x = -0.5 * size_x + (np.arange(cfg.grid_nx) + 0.5) * dx
        y = -0.5 * size_y + (np.arange(cfg.grid_ny) + 0.5) * dy
        layout = get_transverse_port_layout(cfg)

        left = x < (-0.5 * size_x + extension_um + 1e-12)
        right = x > (0.5 * size_x - extension_um - 1e-12)
        input_y = np.abs(y - layout["input_center_y"]) <= (
            0.5 * layout["input_width_y"] + 1e-12
        )
        output_y = np.zeros_like(input_y, dtype=bool)
        for spec in get_output_port_specs(cfg):
            output_y |= np.abs(y - spec["center_y"]) <= (
                0.5 * spec["interface_width_y"] + 1e-12
            )
        mask[np.ix_(left, input_y)] = True
        mask[np.ix_(right, output_y)] = True

    # A connected refinement can pin a small, candidate-specific material
    # skeleton without changing the physical platform for unrelated runs.  This
    # mask is applied both to the forward geometry and to the gradient mask.
    skeleton_path = os.environ.get("PBS_FIXED_MATERIAL_MASK_NPZ", "").strip()
    if skeleton_path:
        if not os.path.isfile(skeleton_path):
            raise FileNotFoundError(
                f"PBS fixed-material mask not found: {skeleton_path}"
            )
        with np.load(skeleton_path) as mask_data:
            key = "mask" if "mask" in mask_data.files else mask_data.files[0]
            skeleton = np.asarray(mask_data[key])
        skeleton = np.squeeze(skeleton)
        if skeleton.shape != mask.shape:
            raise ValueError(
                f"PBS fixed-material mask has shape {skeleton.shape}; "
                f"expected {mask.shape} for platform '{cfg.name}'."
            )
        mask |= skeleton.astype(float) > 0.5
    return mask


def apply_fixed_port_mask(struct, cfg):
    """Resize a structure to the design grid and enforce material lead-ins."""
    struct = resize_structure_to_design_grid(struct, cfg)
    mask = get_fixed_port_mask(cfg)
    if mask.any():
        struct = np.array(struct, copy=True)
        struct[mask] = 1.0
    return struct


def resize_gradient_to_structure_grid(grad, target_shape):
    grad = np.asarray(grad, dtype=float)
    grad = np.squeeze(grad)
    if grad.shape == tuple(target_shape):
        return grad
    return _resize_array(
        grad,
        tuple(target_shape),
        order=1,
        anti_aliasing=True,
        preserve_range=True,
    )


def project_design_gradient_to_structure(grad, cfg, target_shape, struct=None):
    grad = np.asarray(grad, dtype=float)
    grad = np.squeeze(grad)
    if cfg.simulation_dim == 3:
        nx, ny, nz = get_sim_design_grid(cfg)
        grad_3d = grad.reshape(nx, ny, nz)
        if struct is not None and cfg.sidewall_angle_deg > 0.0 and nz > 1:
            from autograd import tensor_jacobian_product

            struct_2d = apply_fixed_port_mask(struct, cfg)
            grad = np.asarray(
                tensor_jacobian_product(_slanted_3d_weights_from_core, 0)(
                    struct_2d, cfg, grad_3d
                ),
                dtype=float,
            )
        else:
            grad = grad_3d.sum(axis=2)
            m = get_design_flare_margin_px(cfg)
            if m > 0:
                # Drop the margin ring: it is derived flare of the edge features, not
                # an independent diffusion variable.
                grad = grad[m:m + cfg.grid_nx, m:m + cfg.grid_ny]
    else:
        grad = grad.reshape(cfg.grid_nx, cfg.grid_ny)
    grad = resize_gradient_to_structure_grid(grad, target_shape)
    mask = get_fixed_port_mask(cfg)
    if mask.any():
        mask_on_target = _resize_array(
            mask.astype(float),
            tuple(target_shape),
            order=0,
            anti_aliasing=False,
            preserve_range=True,
        ) > 0.5
        grad = np.array(grad, copy=True)
        grad[mask_on_target] = 0.0
    return grad


def signed_distance_field_px(mask):
    """Signed distance to the feature boundary, in pixels: >0 inside, <0 outside.

    Used to offset the design's 0.5-level set by a continuous (sub-pixel) amount,
    which dilates each feature along its boundary normal. This replaces integer-
    pixel morphological dilation, whose rounding quantized steep (e.g. 70deg from
    horizontal) sidewalls -- whose per-layer lateral run is sub-pixel -- down to
    zero.
    """
    mask = np.asarray(mask, dtype=bool)
    big = float(max(mask.shape) + 1)
    if mask.all():
        return np.full(mask.shape, big, dtype=float)
    if not mask.any():
        return np.full(mask.shape, -big, dtype=float)
    inside = distance_transform_edt(mask)
    outside = distance_transform_edt(~mask)
    # distance_transform_edt measures pixel-center to pixel-center distance, so the
    # boundary edge lies ~0.5 px nearer than the nearest opposite center.
    # Subtracting 0.5 places the 0.5-coverage transition on the true edge, so a
    # sub-pixel lateral bias shifts the continuous (subpixel-averaged) weights
    # proportionally instead of saturating.
    return np.where(mask, inside - 0.5, -(outside - 0.5))


def signed_distance_field_um(mask, dx_um, dy_um):
    """Physical-distance SDF for rectangular process pixels.

    This reduces exactly to ``signed_distance_field_px(mask) * dx_um`` for
    square pixels and retains physical sidewall offsets when dx and dy differ.
    """
    mask = np.asarray(mask, dtype=bool)
    if np.isclose(dx_um, dy_um, rtol=1e-12, atol=1e-15):
        return signed_distance_field_px(mask) * float(dx_um)
    big = float(max(mask.shape) + 1) * max(float(dx_um), float(dy_um))
    if mask.all():
        return np.full(mask.shape, big, dtype=float)
    if not mask.any():
        return np.full(mask.shape, -big, dtype=float)
    sampling = (float(dx_um), float(dy_um))
    inside = distance_transform_edt(mask, sampling=sampling)
    outside = distance_transform_edt(~mask, sampling=sampling)
    half_cell = 0.5 * min(sampling)
    return np.where(mask, inside - half_cell, -(outside - half_cell))


def _bridge_fixed_ports_across_margin(padded, m, cfg):
    """Extend the fixed port lead-ins through the sidewall flare margin.

    With a 3-D tapered sidewall the MaterialGrid is padded by ``m`` pixels per
    side and the margin ring starts as cladding.  The per-layer flare then
    leaves a top-wide transverse etch gap between the fixed in-grid lead-ins
    and the external ridge ports at x = +/- size_x/2 (only a sub-pixel bottom
    neck connects them), scattering light on every structure.  Fill the port
    footprints across the margin so the MaterialGrid meets the fixed external
    waveguides exactly; the rest of the margin keeps the flare semantics.
    """
    if float(getattr(cfg, "fixed_port_extension_um", 0.0)) <= 0.0:
        return
    _, size_y = get_design_size_xy_um(cfg)
    _, dy = get_design_pixel_sizes_um(cfg)
    y = -0.5 * size_y - m * dy + (np.arange(padded.shape[1]) + 0.5) * dy
    layout = get_transverse_port_layout(cfg)
    input_y = (
        np.abs(y - layout["input_center_y"])
        <= 0.5 * layout["input_width_y"] + 1e-12
    )
    output_y = np.zeros_like(input_y, dtype=bool)
    for spec in get_output_port_specs(cfg):
        output_y |= (
            np.abs(y - spec["center_y"])
            <= 0.5 * spec["interface_width_y"] + 1e-12
        )
    if getattr(cfg, "output_port_ys_um", None) is not None:
        # Multi-port layouts bridge input only on the left margin and outputs
        # only on the right margin to avoid mirroring ports across sides.
        padded[:m, input_y] = 1.0
        padded[padded.shape[0] - m :, output_y] = 1.0
    else:
        port_y = input_y | output_y
        padded[:m, port_y] = 1.0
        padded[padded.shape[0] - m :, port_y] = 1.0


def _slanted_3d_weights_from_core(struct_2d, cfg):
    """Differentiable forward process map from core 2-D density to 3-D weights."""
    import autograd.numpy as anp
    from .process_mapping import offset_density

    m = get_design_flare_margin_px(cfg)
    nx, ny, nz = get_sim_design_grid(cfg)

    # Place the diffusion design in the centre; the margin ring starts as cladding
    # and is the room the base flare expands into.
    if m > 0:
        z_x = anp.zeros((m, cfg.grid_ny), dtype=float)
        padded_x = anp.concatenate((z_x, struct_2d, z_x), axis=0)
        z_y = anp.zeros((nx, m), dtype=float)
        padded = anp.concatenate((z_y, padded_x, z_y), axis=1)
        if float(getattr(cfg, "fixed_port_extension_um", 0.0)) > 0.0:
            bridge = np.zeros((nx, ny), dtype=bool)
            _bridge_fixed_ports_across_margin(bridge, m, cfg)
            padded = anp.where(bridge, 1.0, padded)
    else:
        padded = struct_2d

    if nz <= 1:
        return padded[:, :, None]

    # A vertical sidewall (90 degrees from the wafer plane, represented here as
    # 0 degrees from vertical) is an exact linear extrusion of the continuous
    # 2-D density.  Preserve the grey values instead of passing them through the
    # binary SDF path below.  The matching reverse map is then exactly the sum of
    # the MaterialGrid gradients over z.
    if cfg.sidewall_angle_deg <= 0.0:
        return anp.stack([padded for _ in range(nz)], axis=2)

    dx, dy = get_design_pixel_sizes_um(cfg)
    # Shared relaxed density morphology: match the BEI mid-plane transform,
    # preserve grey constants, and flare binary boundaries into the margin.
    # Offset is measured in um; the separable stencil is not an exact circular
    # Euclidean offset at corners. External ridges retain analytic prisms.
    reference_plane = getattr(cfg, "sidewall_reference_plane", "top").lower()
    if reference_plane not in {"top", "midplane"}:
        raise ValueError(
            f"Unsupported sidewall_reference_plane={reference_plane!r} "
            f"for platform '{cfg.name}'."
        )
    if reference_plane == "midplane":
        # Include both physical endpoints so the supplied mask occurs at
        # zero offset halfway between top and bottom. Negative bias erodes
        # the upper slices; positive bias dilates the lower slices.
        reference_depth = 0.5 * cfg.design_region_thickness_um
    else:
        reference_depth = 0.0
    tan_angle = float(np.tan(np.deg2rad(cfg.sidewall_angle_deg)))

    slices = []
    for iz in range(nz):
        # MaterialGrid nodes run from the block's -z face to its +z face.
        # Thus iz=0 is the ridge bottom and iz=nz-1 is the physical top.
        # Include both endpoints: the bottom flare must cover the full etch
        # depth, while the supplied top mask has exactly zero top-face bias.
        depth_from_top = cfg.design_region_thickness_um * (1.0 - iz / (nz - 1))
        lateral_bias_um = (depth_from_top - reference_depth) * tan_angle
        slices.append(offset_density(padded, lateral_bias_um, dx, dy))
    return anp.stack(slices, axis=2)


def build_3d_process_weights(struct, cfg):
    struct_2d = resize_structure_to_design_grid(struct, cfg)
    return np.asarray(_slanted_3d_weights_from_core(struct_2d, cfg), dtype=float)


def get_cell_size(mp, cfg):
    return _vec3(mp, cfg.cell_size_x, cfg.cell_size_y, cfg.cell_size_z)


def get_resolution(cfg):
    """Meep FDTD resolution (cells/um). Overridable via the RESOLUTION env var so a
    high-resolution validation can reuse the same platform without editing the
    config (e.g. RESOLUTION=40 for a final check, leaving the guidance loop at the
    cheaper configured value). Falls back to the platform's configured resolution.

    Note: 150 nm layers land on integer Yee cells (z-interfaces grid-aligned) only
    at resolution 20/40/60...; 21 gives 3.15 cells/150nm (misaligned).
    """
    env = os.environ.get("RESOLUTION", "").strip()
    if env:
        try:
            return int(env)
        except ValueError:
            return float(env)
    return cfg.resolution


def get_film_bottom_z(cfg):
    return -0.5 * cfg.film_thickness_um


def get_slab_center_z(cfg):
    return get_film_bottom_z(cfg) + 0.5 * cfg.slab_thickness_um


def get_ridge_bottom_z(cfg):
    return get_film_bottom_z(cfg) + cfg.slab_thickness_um


def get_ridge_center_z(cfg):
    if cfg.simulation_dim == 2:
        return 0.0
    return get_ridge_bottom_z(cfg) + 0.5 * cfg.design_region_thickness_um


def get_design_volume(mp, cfg):
    extent_x, extent_y = get_design_extents_um(cfg)
    return mp.Volume(
        center=_vec3(mp, z=get_ridge_center_z(cfg)),
        size=_vec3(
            mp,
            extent_x,
            extent_y,
            cfg.design_region_thickness_um,
        ),
    )


def get_source_size(mp, cfg):
    layout = get_transverse_port_layout(cfg)
    return _vec3(mp, 0, layout["source_span_y"], cfg.source_span_z)


def get_monitor_volume(mp, cfg, x, y, span_y):
    return mp.Volume(
        center=_vec3(mp, x, y, 0),
        size=_vec3(mp, 0, span_y, cfg.monitor_span_z),
    )


def build_pbs_geometry(mp, design_material, cfg, core):
    sx = cfg.cell_size_x
    sy = cfg.cell_size_y
    layout = get_transverse_port_layout(cfg)
    output_specs = get_output_port_specs(cfg)
    wg_thickness = cfg.waveguide_thickness_um
    geometry = []
    if cfg.simulation_dim == 3 and cfg.slab_thickness_um > 0:
        # Lateral confinement: truncate the slab to a finite y-width centred on
        # the device so slab modes cannot propagate to the PML.  Outside this
        # strip the cell defaults to cladding (set via default_material in the
        # Simulation constructor), creating an effective etch trench.
        slab_width_y = float(
            getattr(cfg, "slab_confinement_width_um", None) or sy
        )
        geometry.append(
            mp.Block(
                center=_vec3(
                    mp,
                    z=get_slab_center_z(cfg),
                ),
                material=core,
                size=_vec3(mp, sx, slab_width_y, cfg.slab_thickness_um),
            )
        )
        geometry.extend(
            build_tapered_ridge_blocks(
                mp, cfg, core, center_x=-sx / 4, center_y=layout["input_center_y"], width=layout["input_width_y"], length=sx / 2
            )
        )
        output_taper_length = float(
            getattr(cfg, "output_taper_length_um", 0.0)
        )
        if output_taper_length > 0.0:
            design_size_x, _ = get_design_size_xy_um(cfg)
            taper_start_x = 0.5 * design_size_x
            taper_end_x = taper_start_x + output_taper_length
            if taper_end_x >= 0.5 * sx:
                raise ValueError(
                    f"Platform '{cfg.name}' output taper ends at x={taper_end_x:g} "
                    f"um, outside cell half-width {0.5 * sx:g} um."
                )
            for spec in output_specs:
                center_y = spec["center_y"]
                output_width = spec["width_y"]
                interface_width = spec["interface_width_y"]
                geometry.extend(
                    build_tapered_ridge_taper(
                        mp,
                        cfg,
                        core,
                        x_start=taper_start_x,
                        x_end=taper_end_x,
                        center_y=center_y,
                        width_start=interface_width,
                        width_end=output_width,
                    )
                )
                straight_length = 0.5 * sx - taper_end_x
                geometry.extend(
                    build_tapered_ridge_blocks(
                        mp,
                        cfg,
                        core,
                        center_x=taper_end_x + 0.5 * straight_length,
                        center_y=center_y,
                        width=output_width,
                        length=straight_length,
                    )
                )
        else:
            for spec in output_specs:
                geometry.extend(
                    build_tapered_ridge_blocks(
                        mp, cfg, core, center_x=sx / 4, center_y=spec["center_y"], width=spec["width_y"], length=sx / 2
                    )
                )
    elif cfg.simulation_dim == 3:
        # A full-etch 3-D platform has no residual slab, but its external ports
        # must retain the same physical sidewall as the inverse-design region.
        # Using plain Blocks here would silently turn 70-degree ports into
        # vertical-wall ports and create a non-physical interface mismatch.
        geometry.extend(
            build_tapered_ridge_blocks(
                mp,
                cfg,
                core,
                center_x=-sx / 4,
                center_y=layout["input_center_y"],
                width=layout["input_width_y"],
                length=sx / 2,
            )
        )
        for spec in output_specs:
            geometry.extend(
                build_tapered_ridge_blocks(
                    mp,
                    cfg,
                    core,
                    center_x=sx / 4,
                    center_y=spec["center_y"],
                    width=spec["width_y"],
                    length=sx / 2,
                )
            )
    else:
        geometry.append(
            mp.Block(
                center=_vec3(mp, x=-sx / 4, y=layout["input_center_y"]),
                material=core,
                size=_vec3(mp, sx / 2, layout["input_width_y"], wg_thickness),
            )
        )
        for spec in output_specs:
            geometry.append(
                mp.Block(
                    center=_vec3(mp, x=sx / 4, y=spec["center_y"]),
                    material=core,
                    size=_vec3(mp, sx / 2, spec["width_y"], wg_thickness),
                )
            )
    design_extent_x, design_extent_y = get_design_extents_um(cfg)
    geometry.append(
        mp.Block(
            center=_vec3(mp, z=get_ridge_center_z(cfg)),
            size=_vec3(
                mp,
                design_extent_x,
                design_extent_y,
                cfg.design_region_thickness_um,
            ),
            material=design_material,
        )
    )
    return geometry


def _offset_polygon_xy(vertices, offset):
    """Offset a counter-clockwise convex polygon outwards by ``offset``."""
    vertices = np.asarray(vertices, dtype=float)
    if offset <= 0.0:
        return vertices
    directions = np.roll(vertices, -1, axis=0) - vertices
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    outward = np.column_stack((directions[:, 1], -directions[:, 0]))
    shifted = vertices + float(offset) * outward

    result = []
    for idx in range(len(vertices)):
        prev = (idx - 1) % len(vertices)
        p = shifted[prev]
        r = directions[prev]
        q = shifted[idx]
        s = directions[idx]
        cross_rs = r[0] * s[1] - r[1] * s[0]
        if abs(cross_rs) < 1e-12:
            raise ValueError("Cannot offset polygon with parallel adjacent edges")
        q_minus_p = q - p
        t = (q_minus_p[0] * s[1] - q_minus_p[1] * s[0]) / cross_rs
        result.append(p + t * r)
    return np.asarray(result)


def build_tapered_ridge_taper(
    mp,
    cfg,
    core,
    x_start,
    x_end,
    center_y,
    width_start,
    width_end,
):
    """Fixed linear in-plane taper with the same etched sidewall as the ridge."""
    if x_end <= x_start:
        raise ValueError("Output taper end must lie after its start")
    top_vertices = np.asarray(
        [
            (x_start, center_y - 0.5 * width_start),
            (x_end, center_y - 0.5 * width_end),
            (x_end, center_y + 0.5 * width_end),
            (x_start, center_y + 0.5 * width_start),
        ],
        dtype=float,
    )
    thickness = cfg.waveguide_thickness_um
    angle_rad = (
        float(np.deg2rad(cfg.sidewall_angle_deg))
        if cfg.grid_nz > 1
        else 0.0
    )
    lateral_bias = thickness * np.tan(angle_rad)
    base_vertices = _offset_polygon_xy(top_vertices, lateral_bias)
    z_base = get_ridge_bottom_z(cfg)
    return [
        mp.Prism(
            [_vec3(mp, x, y, z_base) for x, y in base_vertices],
            height=thickness,
            axis=_vec3(mp, 0.0, 0.0, 1.0),
            sidewall_angle=angle_rad,
            material=core,
        )
    ]


def build_tapered_ridge_blocks(mp, cfg, core, center_x, center_y, width, length):
    """Etched ridge waveguide with an analytically exact sloped sidewall.

    Uses a single Meep Prism with native ``sidewall_angle`` instead of a stack of
    dilated blocks: no z-staircase, no sub-pixel quantization. The wide face sits
    on the slab (z = ridge bottom) and the cross-section shrinks toward the top,
    so the nominal width/length are recovered at the top surface. sidewall_angle
    is measured from vertical (0 = vertical wall), matching the design region.
    """
    thickness = cfg.waveguide_thickness_um
    if cfg.grid_nz <= 1 or cfg.sidewall_angle_deg <= 0.0:
        return [
            mp.Block(
                center=_vec3(mp, center_x, center_y, get_ridge_center_z(cfg)),
                material=core,
                size=_vec3(mp, length, width, thickness),
            )
        ]
    angle_rad = float(np.deg2rad(cfg.sidewall_angle_deg))
    if getattr(cfg, "sidewall_reference_plane", "top").lower() == "midplane":
        # build_tapered_ridge_blocks historically accepts the top-face size.
        # Convert a requested mid-plane size to the corresponding top face;
        # the Prism then expands it symmetrically through the mid-plane to the
        # wide bottom face.
        width = width - thickness * np.tan(angle_rad)
        length = length - thickness * np.tan(angle_rad)
        if width <= 0.0 or length <= 0.0:
            raise ValueError(
                f"Mid-plane ridge size is too small for the sidewall of '{cfg.name}'."
            )
    bias = thickness * np.tan(angle_rad)  # one-sided widening at the wide (bottom) face
    half_l = 0.5 * length + bias
    half_w = 0.5 * width + bias
    z_base = get_ridge_bottom_z(cfg)
    vertices = [
        _vec3(mp, center_x - half_l, center_y - half_w, z_base),
        _vec3(mp, center_x + half_l, center_y - half_w, z_base),
        _vec3(mp, center_x + half_l, center_y + half_w, z_base),
        _vec3(mp, center_x - half_l, center_y + half_w, z_base),
    ]
    return [
        mp.Prism(
            vertices,
            height=thickness,
            axis=_vec3(mp, 0.0, 0.0, 1.0),
            sidewall_angle=angle_rad,
            material=core,
        )
    ]


def build_pbs_simulation(mp, mpa, struct, pol, platform="soi", fcen=None, fwidth=None):
    cfg = get_pbs_platform_config(platform)
    fcen = (1 / cfg.wavelength_um) if fcen is None else fcen
    if fwidth is None:
        _env_sw = os.environ.get("PBS_SOURCE_WIDTH", "").strip()
        source_width = float(_env_sw) if _env_sw else float(cfg.source_width)
        fwidth = source_width * fcen
    core, top_cladding, bottom_cladding = create_pbs_mediums(mp, cfg, fcen)
    parity = get_pbs_mode_parity(mp, cfg, pol)

    flattened_weights = flatten_design_weights(struct, cfg)

    design_variables = mp.MaterialGrid(
        make_design_grid(mp, cfg),
        top_cladding,
        core,
        grid_type="U_MEAN",
    )
    design_variables.update_weights(flattened_weights)

    design_region = mpa.DesignRegion(
        design_variables,
        volume=get_design_volume(mp, cfg),
    )

    if cfg.simulation_dim == 3:
        boundary_layers = [
            mp.PML(cfg.pml_x or cfg.pml_thickness, direction=mp.X),
            mp.PML(cfg.pml_y or cfg.pml_thickness, direction=mp.Y),
            mp.PML(cfg.pml_z or cfg.pml_thickness, direction=mp.Z),
        ]
    else:
        boundary_layers = [
            mp.PML(cfg.pml_x or cfg.pml_thickness, direction=mp.X),
            mp.PML(cfg.pml_y or cfg.pml_thickness, direction=mp.Y),
        ]

    layout = get_transverse_port_layout(cfg)
    source_volume = mp.Volume(
        center=_vec3(mp, cfg.source_x, layout["input_center_y"], 0),
        size=get_source_size(mp, cfg),
    )

    def _make_source(band_index):
        return mp.EigenModeSource(
            mp.GaussianSource(
                frequency=fcen,
                fwidth=fwidth,
            ),
            eig_parity=parity,
            eig_band=band_index,
            direction=mp.NO_DIRECTION,
            eig_kpoint=_vec3(mp, cfg.kpoint_x, 0, 0),
            size=get_source_size(mp, cfg),
            center=_vec3(mp, cfg.source_x, layout["input_center_y"], 0),
        )

    if cfg.simulation_dim != 3:
        cached_source_band = 1
    else:
        cached_source_band = _PBS_BAND_CACHE.get(
            _pbs_band_cache_key(cfg, fcen, source_volume, pol, parity)
        )

    _env_tol = os.environ.get("PBS_SUBPIXEL_TOL", "").strip()
    subpixel_tol = float(_env_tol) if _env_tol else 1e-4
    _env_maxeval = os.environ.get("PBS_SUBPIXEL_MAXEVAL", "").strip()
    subpixel_maxeval = int(_env_maxeval) if _env_maxeval else 100000

    sim = mp.Simulation(
        cell_size=get_cell_size(mp, cfg),
        boundary_layers=boundary_layers,
        geometry=build_stack_geometry(mp, cfg, core, top_cladding, bottom_cladding)
        + build_pbs_geometry(mp, design_variables, cfg, core),
        sources=[_make_source(cached_source_band)] if cached_source_band is not None else [],
        eps_averaging=True,
        subpixel_tol=subpixel_tol,
        subpixel_maxeval=subpixel_maxeval,
        resolution=get_resolution(cfg),
        default_material=top_cladding,
    )

    # On the first cold 3-D call, resolve the polarization band via MPB and
    # populate the cache; subsequent calls pass the source directly to mp.Simulation
    # so init_sim() and 3-D subpixel averaging only execute once per polarization.
    if cached_source_band is None:
        source_band = select_pol_band(mp, sim, cfg, fcen, source_volume, pol, parity)
        sim.change_sources([_make_source(source_band)])

    return {
        "cfg": cfg,
        "sim": sim,
        "core": core,
        "cladding": top_cladding,
        "parity": parity,
        "pol": pol,
        "fcen": fcen,
        "design_variables": design_variables,
        "design_region": design_region,
        "flattened_weights": flattened_weights.copy(),
    }


def build_stack_geometry(mp, cfg, core, top_cladding, bottom_cladding):
    if cfg.simulation_dim != 3:
        return []
    geometry = []
    if cfg.bottom_cladding_thickness_um > 0:
        geometry.append(
            mp.Block(
                center=_vec3(
                    mp,
                    z=-0.5 * cfg.cell_size_z + 0.5 * cfg.bottom_cladding_thickness_um,
                ),
                material=bottom_cladding,
                size=_vec3(mp, cfg.cell_size_x, cfg.cell_size_y, cfg.bottom_cladding_thickness_um),
            )
        )
    if cfg.top_cladding_thickness_um > 0:
        geometry.append(
            mp.Block(
                center=_vec3(
                    mp,
                    z=0.5 * cfg.cell_size_z - 0.5 * cfg.top_cladding_thickness_um,
                ),
                material=top_cladding,
                size=_vec3(mp, cfg.cell_size_x, cfg.cell_size_y, cfg.top_cladding_thickness_um),
            )
        )
    return geometry


def build_pbs_ports(mp, mpa, sim, cfg, parity, pol, fcen):
    layout = get_transverse_port_layout(cfg)

    source_volume = get_monitor_volume(
        mp,
        cfg,
        cfg.monitor_x_in,
        layout["input_center_y"],
        layout["input_monitor_span_y"],
    )
    top_volume = get_monitor_volume(
        mp,
        cfg,
        cfg.monitor_x_out,
        layout["output_center_y"],
        layout["output_top_monitor_span_y"],
    )
    bottom_volume = get_monitor_volume(
        mp,
        cfg,
        cfg.monitor_x_out,
        -layout["output_center_y"],
        layout["output_bottom_monitor_span_y"],
    )

    # The band index of the desired polarization can differ between the narrow
    # input waveguide and the wider (multimode) output waveguides, so resolve it
    # independently per monitor plane.
    source_band = select_pol_band(mp, sim, cfg, fcen, source_volume, pol, parity)
    top_band = select_pol_band(mp, sim, cfg, fcen, top_volume, pol, parity)
    bottom_band = select_pol_band(mp, sim, cfg, fcen, bottom_volume, pol, parity)

    port_source = mpa.EigenmodeCoefficient(
        sim,
        source_volume,
        mode=source_band,
        eig_parity=parity,
    )
    port_top = mpa.EigenmodeCoefficient(
        sim,
        top_volume,
        mode=top_band,
        eig_parity=parity,
    )
    port_bottom = mpa.EigenmodeCoefficient(
        sim,
        bottom_volume,
        mode=bottom_band,
        eig_parity=parity,
    )
    return port_source, port_top, port_bottom


def build_multi_output_ports(mp, mpa, sim, cfg, parity, pol, fcen):
    """Build input and arbitrary-count output EigenmodeCoefficient monitors."""
    layout = get_transverse_port_layout(cfg)
    source_volume = get_monitor_volume(
        mp,
        cfg,
        cfg.monitor_x_in,
        layout["input_center_y"],
        layout["input_monitor_span_y"],
    )
    source_band = select_pol_band(mp, sim, cfg, fcen, source_volume, pol, parity)
    port_source = mpa.EigenmodeCoefficient(
        sim,
        source_volume,
        mode=source_band,
        eig_parity=parity,
    )
    output_ports = []
    for spec in get_output_port_specs(cfg):
        out_volume = get_monitor_volume(
            mp,
            cfg,
            cfg.monitor_x_out,
            spec["center_y"],
            spec["monitor_span_y"],
        )
        out_band = select_pol_band(mp, sim, cfg, fcen, out_volume, pol, parity)
        output_ports.append(
            mpa.EigenmodeCoefficient(
                sim,
                out_volume,
                mode=out_band,
                eig_parity=parity,
            )
        )
    return port_source, output_ports


def build_pbs_input_reflection_ports(
    mp,
    mpa,
    sim,
    cfg,
    max_mode=4,
    monitor_span_y=None,
):
    """Backward input-plane coefficients including both transverse parities.

    A single backward TE0 coefficient misses radiation, slab content, and
    higher-order back-scattering.  Scanning several no-parity bands on a wider
    aperture provides a differentiable approximation to total reflected modal
    power without adding another FDTD solve.
    """
    max_mode = int(max_mode)
    if max_mode < 1:
        raise ValueError(f"max_mode must be at least 1, got {max_mode}")
    layout = get_transverse_port_layout(cfg)
    span_y = (
        layout["input_monitor_span_y"]
        if monitor_span_y is None
        else float(monitor_span_y)
    )
    if span_y <= 0.0:
        raise ValueError(f"monitor_span_y must be positive, got {span_y}")
    volume = get_monitor_volume(
        mp,
        cfg,
        cfg.monitor_x_in,
        layout["input_center_y"],
        span_y,
    )
    no_parity = getattr(mp, "NO_PARITY", 0)
    bands = list(range(1, max_mode + 1))
    coefficients = [
        mpa.EigenmodeCoefficient(
            sim,
            volume,
            mode=band,
            forward=False,
            eig_parity=no_parity,
        )
        for band in bands
    ]
    return coefficients, bands


def build_pbs_output_mode_mismatch_ports(
    mp,
    mpa,
    sim,
    cfg,
    parity,
    pol,
    fcen,
    max_mode=4,
    monitor_span_y=2.2,
):
    """Build output monitors for modes other than the selected fundamental.

    The production WDM objective monitors only the selected quasi-TE/TM mode at
    each output.  Power converted into other eigenmodes is therefore invisible
    to both the objective value and its gradient.  These wider-aperture monitors
    expose that mode-mismatch power without changing the production TE0
    normalization used by :func:`build_pbs_ports`.

    Returns ``(top_coefficients, bottom_coefficients, top_bands, bottom_bands)``.
    The selected polarization band is excluded independently for each port.
    """
    max_mode = int(max_mode)
    if max_mode < 1:
        raise ValueError(f"max_mode must be at least 1, got {max_mode}")
    monitor_span_y = float(monitor_span_y)
    if monitor_span_y <= 0.0:
        raise ValueError(
            f"monitor_span_y must be positive, got {monitor_span_y}"
        )

    layout = get_transverse_port_layout(cfg)
    top_volume = get_monitor_volume(
        mp,
        cfg,
        cfg.monitor_x_out,
        layout["output_center_y"],
        monitor_span_y,
    )
    bottom_volume = get_monitor_volume(
        mp,
        cfg,
        cfg.monitor_x_out,
        -layout["output_center_y"],
        monitor_span_y,
    )
    # Resolve the fundamental on the same wide aperture used by the mismatch
    # coefficients. Reusing a band chosen on the narrow production aperture can
    # exclude the wrong mode when radiation/slab bands reorder.
    top_selected_band = select_pol_band(
        mp, sim, cfg, fcen, top_volume, pol, parity
    )
    bottom_selected_band = select_pol_band(
        mp, sim, cfg, fcen, bottom_volume, pol, parity
    )
    top_bands = [
        band for band in range(1, max_mode + 1)
        if band != top_selected_band
    ]
    bottom_bands = [
        band for band in range(1, max_mode + 1)
        if band != bottom_selected_band
    ]
    top_coefficients = [
        mpa.EigenmodeCoefficient(
            sim,
            top_volume,
            mode=band,
            eig_parity=parity,
        )
        for band in top_bands
    ]
    bottom_coefficients = [
        mpa.EigenmodeCoefficient(
            sim,
            bottom_volume,
            mode=band,
            eig_parity=parity,
        )
        for band in bottom_bands
    ]
    return top_coefficients, bottom_coefficients, top_bands, bottom_bands
