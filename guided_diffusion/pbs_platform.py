from dataclasses import dataclass, replace
from typing import Optional, Tuple


@dataclass(frozen=True)
class PBSPlatformConfig:
    name: str
    simulation_dim: int
    cladding_index: float
    core_index: Optional[float] = None
    core_epsilon_diag: Optional[Tuple[float, float, float]] = None
    top_cladding_index: Optional[float] = None
    bottom_cladding_index: Optional[float] = None
    resolution: int = 21
    cell_size_x: float = 10.0
    cell_size_y: float = 10.0
    cell_size_z: float = 0.0
    pml_thickness: float = 2.0
    wavelength_um: float = 1.55
    source_width: float = 0.2
    source_x: float = -2.7
    source_span_y: float = 2.0
    source_span_z: float = 0.0
    kpoint_x: float = 1.0
    grid_nx: int = 64
    grid_ny: int = 64
    grid_nz: int = 1
    design_region_size_um: float = 3.0
    # Optional rectangular design dimensions.  When unset, preserve the legacy
    # square region described by design_region_size_um.
    design_region_size_x_um: Optional[float] = None
    design_region_size_y_um: Optional[float] = None
    design_region_thickness_um: float = 0.0
    film_thickness_um: float = 0.0
    etch_depth_um: float = 0.0
    slab_thickness_um: float = 0.0
    top_cladding_thickness_um: float = 0.0
    bottom_cladding_thickness_um: float = 0.0
    input_wg_width: float = 1.0
    output_wg_width: float = 0.5
    output_top_wg_width_um: Optional[float] = None
    output_bottom_wg_width_um: Optional[float] = None
    waveguide_thickness_um: float = 0.0
    output_offset_y: float = 0.8
    monitor_x_in: float = -2.5
    monitor_x_out: float = 2.5
    monitor_span_y_in: float = 2.0
    monitor_span_y_out: float = 1.0
    monitor_span_y_out_top_um: Optional[float] = None
    monitor_span_y_out_bottom_um: Optional[float] = None
    output_port_ys_um: Optional[Tuple[float, ...]] = None
    output_port_monitor_spans_y_um: Optional[Tuple[float, ...]] = None
    monitor_span_z: float = 0.0
    cross_weight: float = 0.5
    dominant_field_te: str = "Ez"
    dominant_field_tm: str = "Ex"
    crystal_cut: str = "isotropic"
    meep_material_name: Optional[str] = None
    sidewall_angle_deg: float = 0.0
    loss_db_per_cm: float = 0.0
    dispersion_ref_wavelength_um: float = 1.55
    ordinary_index_ref: Optional[float] = None
    extraordinary_index_ref: Optional[float] = None
    ordinary_dispersion_slope: float = 0.0
    extraordinary_dispersion_slope: float = 0.0
    cladding_index_ref: Optional[float] = None
    cladding_dispersion_slope: float = 0.0
    objective_wavelengths_um: Optional[Tuple[float, ...]] = None
    objective_wavelength_weights: Optional[Tuple[float, ...]] = None
    optic_axis: Optional[Tuple[float, float, float]] = None
    pml_x: Optional[float] = None
    pml_y: Optional[float] = None
    pml_z: Optional[float] = None
    align_waveguides_to_pixels: bool = False
    # Snap only the margin-padded MaterialGrid volume to an integer number of
    # FDTD pixels. The nominal inverse-design footprint remains unchanged.
    snap_padded_design_extent_to_fdtd_grid: bool = False
    # Length of material-only port lead-ins enforced inside the design region.
    # Zero preserves the legacy fully-free topology; WDM uses a short lead-in so
    # the MaterialGrid cannot sever the fixed external waveguides at x=+/-L/2.
    fixed_port_extension_um: float = 0.0
    # Optional fixed output mode adapter outside the inverse-design region.
    # The design-side width tapers linearly to output_wg_width over this length.
    output_interface_width_um: Optional[float] = None
    output_top_interface_width_um: Optional[float] = None
    output_bottom_interface_width_um: Optional[float] = None
    output_taper_length_um: float = 0.0
    # Lateral confinement for the partial-etch slab.  When None the slab spans
    # the full cell (legacy behaviour, prone to slab-mode leakage).  When set,
    # the slab Block is truncated to this width (in y) centred on the device;
    # outside it the cell defaults to cladding, cutting off lateral slab modes.
    slab_confinement_width_um: Optional[float] = None
    # Paper-style 2-D birefringent effective-index reduction.  Each wavelength
    # band supplies the bulk ordinary/extraordinary LN permittivity; the ridge
    # and residual-slab effective tensors are extracted from symmetric slab
    # modes using film_thickness_um and slab_thickness_um.
    bei_enabled: bool = False
    bei_band_wavelengths_um: Optional[Tuple[float, ...]] = None
    bei_ordinary_epsilon: Optional[Tuple[float, ...]] = None
    bei_extraordinary_epsilon: Optional[Tuple[float, ...]] = None
    bei_cladding_epsilon: Optional[float] = None
    bei_sidewall_angle_from_horizontal_deg: Optional[float] = None
    # Plane represented by the external optimization variables in a 2-D BEI
    # run. A top-plane mask is mapped to the etched-region midplane before the
    # solve; the default preserves all existing midplane-defined platforms.
    bei_design_reference_plane: str = "midplane"
    # The paper's TE-like field is in the simulation plane (Ex/Ey, with Hz).
    # This differs from the legacy 2-D convention in this project, where "TE"
    # selects the out-of-plane Ez branch.
    two_dimensional_te_in_plane: bool = False
    # WDM routing convention used by wdm_sim; the other wavelength is sent to
    # the opposite port.  The paper routes 775 nm downward and 1550 nm upward.
    wdm_short_output_port: str = "top"
    # Physical reference plane of a 2-D mask reconstructed into a sloped 3-D
    # ridge. Legacy platforms define widths at the top face. BEI designs use
    # the etched-region mid-plane, as in the paper.
    sidewall_reference_plane: str = "top"
    # Use the tabulated ordinary/extraordinary bulk permittivities in the BEI
    # band table directly in a 3-D validation model.
    banded_bulk_material_enabled: bool = False
    # Native diffusion images use (height, width), whereas Meep MaterialGrid
    # arrays use (propagation x, transverse y).  Rectangular short-edge-port
    # models therefore enter/leave the simulator transposed.
    model_image_transpose: bool = False
    # Default Meep maximum_run_time used by diagnostic/refinement helpers.
    default_max_run_time: float = 100.0
    # 2-D effective-index reduction supporting both in-plane TE0 (Ex, Ey) and
    # out-of-plane TM0 (Ez) on any axis-aligned crystal orientation.
    effective_index_2d_enabled: bool = False


PBS_PLATFORM_CONFIGS = {
    "soi": PBSPlatformConfig(
        name="soi",
        simulation_dim=3,
        cladding_index=1.44,
        core_index=3.4,
        resolution=40,
        cell_size_z=2.22,
        source_span_z=1.2,
        input_wg_width=1.0,
        output_wg_width=0.5,
        design_region_thickness_um=0.22,
        film_thickness_um=0.22,
        top_cladding_thickness_um=1.0,
        bottom_cladding_thickness_um=1.0,
        waveguide_thickness_um=0.22,
        output_offset_y=0.8,
        monitor_span_z=1.2,
        dominant_field_te="Ez",
        dominant_field_tm="Ex",
        pml_z=0.5,
        align_waveguides_to_pixels=True,
    ),
    "tfln": PBSPlatformConfig(
        name="tfln",
        simulation_dim=3,
        cladding_index=1.44,
        meep_material_name=None,
        top_cladding_index=1.44,
        bottom_cladding_index=1.44,
        grid_nx=128,
        grid_ny=128,
        grid_nz=8,
        cell_size_x=14.0,
        cell_size_y=14.0,
        cell_size_z=8.0,
        source_span_y=2.4,
        source_span_z=1.8,
        design_region_size_um=6.0,
        design_region_thickness_um=0.35,
        film_thickness_um=0.6,
        etch_depth_um=0.35,
        slab_thickness_um=0.25,
        top_cladding_thickness_um=1.3,
        bottom_cladding_thickness_um=1.3,
        input_wg_width=1.0,
        output_wg_width=0.8,
        waveguide_thickness_um=0.35,
        output_offset_y=1.2,
        monitor_x_in=-3.5,
        monitor_x_out=3.5,
        monitor_span_y_in=2.4,
        monitor_span_y_out=1.2,
        monitor_span_z=1.8,
        dominant_field_te="Ey",
        dominant_field_tm="Ez",
        crystal_cut="z-cut",
        sidewall_angle_deg=12.0,
        loss_db_per_cm=0.2,
        dispersion_ref_wavelength_um=1.55,
        ordinary_index_ref=2.211,
        extraordinary_index_ref=2.138,
        ordinary_dispersion_slope=-0.03,
        extraordinary_dispersion_slope=-0.025,
        cladding_index_ref=1.444,
        cladding_dispersion_slope=-0.01,
        objective_wavelengths_um=(1.50, 1.55, 1.60),
        objective_wavelength_weights=(0.25, 0.5, 0.25),
        optic_axis=(0.0, 0.0, 1.0),
        pml_x=2.0,
        pml_y=2.0,
        pml_z=1.0,
    ),
    # 300nm TFLN film, 150nm partial etch, 150nm slab, 70° sidewall measured from
    # the horizontal substrate (== 20° from vertical). The lateral_bias formula in
    # pbs_builder uses depth*tan(angle), i.e. angle-from-vertical, so a 70°-from-
    # horizontal wall is encoded as sidewall_angle_deg=20.0.
    "tfln_70": PBSPlatformConfig(
        name="tfln_70",
        simulation_dim=3,
        cladding_index=1.44,
        meep_material_name=None,
        top_cladding_index=1.44,
        bottom_cladding_index=1.44,
        grid_nx=64,
        grid_ny=64,
        grid_nz=8,
        cell_size_x=14.0,
        cell_size_y=14.0,
        cell_size_z=8.0,
        # Source must sit in the input waveguide LEFT of the design region
        # (x<-3) so the input monitor at x=-3.5 is in FRONT of it and measures
        # forward-injected power; otherwise source_coef~0 and FOM blows up.
        source_x=-4.0,
        source_span_y=2.4,
        source_span_z=1.8,
        design_region_size_um=6.0,
        design_region_thickness_um=0.15,
        film_thickness_um=0.3,
        etch_depth_um=0.15,
        slab_thickness_um=0.15,
        top_cladding_thickness_um=1.3,
        bottom_cladding_thickness_um=1.3,
        input_wg_width=1.0,
        output_wg_width=2.0,
        waveguide_thickness_um=0.15,
        # Two 2.0um output WGs at top/bottom. Offset 2.0 puts the outer edges
        # exactly on the nominal 6um design-region boundary: spans [1,3] and
        # [-3,-1], leaving a 2um center gap.
        # Two 2.0um output WGs at top/bottom. Offset 2.0 puts the outer edges
        # exactly on the nominal 6um design-region boundary: spans [1,3] and
        # [-3,-1], leaving a 2um center gap.
        output_offset_y=2.0,
        monitor_x_in=-3.5,
        monitor_x_out=3.5,
        monitor_span_y_in=2.4,
        monitor_span_y_out=2.2,
        monitor_span_z=1.8,
        dominant_field_te="Ey",
        dominant_field_tm="Ez",
        # X-cut, Y-propagation: surface normal (lab z) = crystal X, light
        # propagates along crystal Y (= the lab-x waveguide axis here), so the
        # optic axis (c-axis, crystal Z) lies IN-PLANE perpendicular to it = lab y.
        # Result: TE (Ey, in-plane) sees ne; TM (Ez, out-of-plane) sees no (the
        # HIGHER index) -> the out-of-plane TM is better confined than in z-cut,
        # easing the chronic TM weakness. No geometry rotation needed (only the
        # crystal orientation relative to propagation matters).
        crystal_cut="x-cut",
        sidewall_angle_deg=20.0,  # 70° from horizontal == 20° from vertical
        loss_db_per_cm=0.2,
        dispersion_ref_wavelength_um=1.55,
        ordinary_index_ref=2.211,
        extraordinary_index_ref=2.138,
        ordinary_dispersion_slope=-0.03,
        extraordinary_dispersion_slope=-0.025,
        cladding_index_ref=1.444,
        cladding_dispersion_slope=-0.01,
        objective_wavelengths_um=(1.55,),
        objective_wavelength_weights=(1.0,),
        optic_axis=(0.0, 1.0, 0.0),
        pml_x=2.0,
        pml_y=2.0,
        pml_z=1.0,
    ),
    # 1x1 TE-pass polarizer environment based on tfln_70. This keeps the same
    # x-cut, crystal-Y propagation material orientation and 70deg TFLN stack, but
    # uses a single centered 1um output waveguide.
    "tfln_70_polarizer": PBSPlatformConfig(
        name="tfln_70_polarizer",
        simulation_dim=3,
        cladding_index=1.44,
        meep_material_name=None,
        top_cladding_index=1.44,
        bottom_cladding_index=1.44,
        grid_nx=64,
        grid_ny=64,
        grid_nz=8,
        cell_size_x=14.0,
        cell_size_y=14.0,
        cell_size_z=8.0,
        source_x=-4.0,
        source_span_y=2.4,
        source_span_z=1.8,
        design_region_size_um=6.0,
        design_region_thickness_um=0.15,
        film_thickness_um=0.3,
        etch_depth_um=0.15,
        slab_thickness_um=0.15,
        top_cladding_thickness_um=1.3,
        bottom_cladding_thickness_um=1.3,
        input_wg_width=1.0,
        output_wg_width=1.0,
        waveguide_thickness_um=0.15,
        output_offset_y=0.0,
        monitor_x_in=-3.5,
        monitor_x_out=3.5,
        monitor_span_y_in=2.4,
        monitor_span_y_out=1.2,
        monitor_span_z=1.8,
        dominant_field_te="Ey",
        dominant_field_tm="Ez",
        crystal_cut="x-cut",
        sidewall_angle_deg=20.0,
        loss_db_per_cm=0.2,
        dispersion_ref_wavelength_um=1.55,
        ordinary_index_ref=2.211,
        extraordinary_index_ref=2.138,
        ordinary_dispersion_slope=-0.03,
        extraordinary_dispersion_slope=-0.025,
        cladding_index_ref=1.444,
        cladding_dispersion_slope=-0.01,
        objective_wavelengths_um=(1.55,),
        objective_wavelength_weights=(1.0,),
        optic_axis=(0.0, 1.0, 0.0),
        pml_x=2.0,
        pml_y=2.0,
        pml_z=1.0,
    ),
    # 1x2 TE-pass polarizer with a side/dump output. The upper output
    # (y=+offset) is the desired TE through port; the lower output
    # (y=-offset) is available as a TM dump/leakage port.
    "tfln_70_polarizer_dump": PBSPlatformConfig(
        name="tfln_70_polarizer_dump",
        simulation_dim=3,
        cladding_index=1.44,
        meep_material_name=None,
        top_cladding_index=1.44,
        bottom_cladding_index=1.44,
        grid_nx=64,
        grid_ny=64,
        grid_nz=8,
        cell_size_x=14.0,
        cell_size_y=14.0,
        cell_size_z=8.0,
        source_x=-4.0,
        source_span_y=2.4,
        source_span_z=1.8,
        design_region_size_um=6.0,
        design_region_thickness_um=0.15,
        film_thickness_um=0.3,
        etch_depth_um=0.15,
        slab_thickness_um=0.15,
        top_cladding_thickness_um=1.3,
        bottom_cladding_thickness_um=1.3,
        input_wg_width=1.0,
        # Two 1.5 um outputs centered at y=+/-1.75 um. Their nominal top-face
        # edge gap is 2.0 um; with the 20-degree sidewall flare the ridge-bottom
        # gap remains about 1.89 um.
        output_wg_width=1.5,
        waveguide_thickness_um=0.15,
        output_offset_y=1.75,
        monitor_x_in=-3.5,
        monitor_x_out=3.5,
        monitor_span_y_in=2.4,
        # Monitors share the waveguide centers. Their ranges are upper
        # [0.55, 2.95] and lower [-2.95, -0.55], leaving a 1.1 um gap and
        # remaining inside the nominal y=[-3, 3] design extent.
        monitor_span_y_out=2.4,
        monitor_span_z=1.8,
        dominant_field_te="Ey",
        dominant_field_tm="Ez",
        crystal_cut="x-cut",
        sidewall_angle_deg=20.0,
        loss_db_per_cm=0.2,
        dispersion_ref_wavelength_um=1.55,
        ordinary_index_ref=2.211,
        extraordinary_index_ref=2.138,
        ordinary_dispersion_slope=-0.03,
        extraordinary_dispersion_slope=-0.025,
        cladding_index_ref=1.444,
        cladding_dispersion_slope=-0.01,
        objective_wavelengths_um=(1.55,),
        objective_wavelength_weights=(1.0,),
        optic_axis=(0.0, 1.0, 0.0),
        pml_x=2.0,
        pml_y=2.0,
        pml_z=1.0,
    ),
    # Same 70deg x-cut TFLN geometry as tfln_70, but with crystal-Z propagation:
    # lab x (waveguide propagation) is the crystal c-axis. Since the extraordinary
    # axis is longitudinal, both transverse TE(Ey) and TM(Ez) components see no.
    "tfln_70_xcut_zprop": PBSPlatformConfig(
        name="tfln_70_xcut_zprop",
        simulation_dim=3,
        cladding_index=1.44,
        meep_material_name=None,
        top_cladding_index=1.44,
        bottom_cladding_index=1.44,
        grid_nx=64,
        grid_ny=64,
        grid_nz=8,
        cell_size_x=14.0,
        cell_size_y=14.0,
        cell_size_z=8.0,
        source_x=-4.0,
        source_span_y=2.4,
        source_span_z=1.8,
        design_region_size_um=6.0,
        design_region_thickness_um=0.15,
        film_thickness_um=0.3,
        etch_depth_um=0.15,
        slab_thickness_um=0.15,
        top_cladding_thickness_um=1.3,
        bottom_cladding_thickness_um=1.3,
        input_wg_width=1.0,
        output_wg_width=1.0,
        waveguide_thickness_um=0.15,
        # Keep the same 2um center gap: spans [1,2] and [-2,-1].
        output_offset_y=1.5,
        monitor_x_in=-3.5,
        monitor_x_out=3.5,
        monitor_span_y_in=2.4,
        monitor_span_y_out=1.2,
        monitor_span_z=1.8,
        dominant_field_te="Ey",
        dominant_field_tm="Ez",
        crystal_cut="x-cut-z-prop",
        sidewall_angle_deg=20.0,
        loss_db_per_cm=0.2,
        dispersion_ref_wavelength_um=1.55,
        ordinary_index_ref=2.211,
        extraordinary_index_ref=2.138,
        ordinary_dispersion_slope=-0.03,
        extraordinary_dispersion_slope=-0.025,
        cladding_index_ref=1.444,
        cladding_dispersion_slope=-0.01,
        objective_wavelengths_um=(1.55,),
        objective_wavelength_weights=(1.0,),
        optic_axis=(1.0, 0.0, 0.0),
        pml_x=2.0,
        pml_y=2.0,
        pml_z=1.0,
    ),
    # 300nm TFLN film, 150nm partial etch, 150nm slab, 90° sidewall (topology opt, grid_nz=1)
    "tfln_topo": PBSPlatformConfig(
        name="tfln_topo",
        simulation_dim=3,
        cladding_index=1.44,
        meep_material_name=None,
        top_cladding_index=1.44,
        bottom_cladding_index=1.44,
        grid_nx=64,
        grid_ny=64,
        grid_nz=1,
        cell_size_x=14.0,
        cell_size_y=14.0,
        cell_size_z=5.0,
        # Source must sit in the input waveguide LEFT of the design region
        # (x<-3) so the input monitor at x=-3.5 is in FRONT of it and measures
        # forward-injected power; otherwise source_coef~0 and FOM blows up.
        source_x=-4.0,
        source_span_y=2.4,
        source_span_z=1.5,
        design_region_size_um=6.0,
        design_region_thickness_um=0.15,
        film_thickness_um=0.3,
        etch_depth_um=0.15,
        slab_thickness_um=0.15,
        top_cladding_thickness_um=1.3,
        bottom_cladding_thickness_um=1.3,
        input_wg_width=1.0,
        output_wg_width=2.0,
        waveguide_thickness_um=0.15,
        output_offset_y=1.75,
        monitor_x_in=-3.5,
        monitor_x_out=4.0,
        monitor_span_y_in=2.4,
        monitor_span_y_out=2.0,
        monitor_span_z=1.5,
        dominant_field_te="Ey",
        dominant_field_tm="Ez",
        crystal_cut="z-cut",
        sidewall_angle_deg=90.0,
        loss_db_per_cm=0.2,
        dispersion_ref_wavelength_um=1.55,
        ordinary_index_ref=2.211,
        extraordinary_index_ref=2.138,
        ordinary_dispersion_slope=-0.03,
        extraordinary_dispersion_slope=-0.025,
        cladding_index_ref=1.444,
        cladding_dispersion_slope=-0.01,
        objective_wavelengths_um=(1.55,),
        objective_wavelength_weights=(1.0,),
        optic_axis=(0.0, 0.0, 1.0),
        pml_x=2.0,
        pml_y=2.0,
        pml_z=1.0,
    ),
}

# Two-dimensional BEI counterpart of the 300-nm X-cut TFLN stack.  The
# MaterialGrid represents the etched-region mid-plane: low density is the
# 150-nm residual slab tensor and high density is the unetched 300-nm-film
# tensor.  Bulk permittivities and the nondispersive-per-band convention match
# Table I / Methods of the paper; the 150-nm residual slab indices are computed
# from the symmetric TE0 slab equation because Table I stops at a 120-nm etch.
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_30x10"] = PBSPlatformConfig(
    name="tfln_xcut_bei_300_150_wdm_30x10",
    simulation_dim=2,
    cladding_index=1.0,
    resolution=20,
    cell_size_x=42.0,
    cell_size_y=16.0,
    cell_size_z=0.0,
    pml_thickness=2.0,
    source_x=-17.0,
    source_span_y=2.4,
    source_span_z=0.0,
    grid_nx=600,
    grid_ny=200,
    grid_nz=1,
    design_region_size_um=10.0,
    design_region_size_x_um=30.0,
    design_region_size_y_um=10.0,
    design_region_thickness_um=0.0,
    film_thickness_um=0.3,
    etch_depth_um=0.15,
    slab_thickness_um=0.15,
    input_wg_width=1.0,
    output_wg_width=1.0,
    waveguide_thickness_um=0.0,
    # Two 1-um outputs with a 1-um edge-to-edge gap.
    output_offset_y=1.0,
    monitor_x_in=-16.0,
    monitor_x_out=16.0,
    monitor_span_y_in=2.4,
    monitor_span_y_out=1.4,
    monitor_span_z=0.0,
    fixed_port_extension_um=0.5,
    dominant_field_te="Ey",
    dominant_field_tm="Ez",
    crystal_cut="x-cut-bei",
    # 63 degrees from horizontal equals 27 degrees from vertical.  The 2-D
    # simulation uses only the mid-plane; these values document/reconstruct the
    # physical sidewall and its design-rule correction.
    sidewall_angle_deg=27.0,
    optic_axis=(0.0, 1.0, 0.0),
    objective_wavelengths_um=(0.775, 1.55),
    objective_wavelength_weights=(0.5, 0.5),
    pml_x=2.0,
    pml_y=2.0,
    bei_enabled=True,
    bei_band_wavelengths_um=(0.775, 1.55),
    bei_ordinary_epsilon=(5.109, 4.873),
    bei_extraordinary_epsilon=(4.752, 4.585),
    bei_cladding_epsilon=2.085,
    bei_sidewall_angle_from_horizontal_deg=63.0,
    two_dimensional_te_in_plane=True,
    wdm_short_output_port="bottom",
)

# BEI material reduction on the project's established compact 6x6 WDM layout.
# The 64x64 process grid, +/-2 um output centres, 1-um external waveguides,
# source/monitor positions and fixed half-micron port lead-ins match the
# existing tfln_70_wdm_out1p0 optimisation environment.  Only the vertical
# 300/150/150-nm X-cut stack is reduced to the paper's anisotropic 2-D tensors.
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_6x6"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_30x10"],
    name="tfln_xcut_bei_300_150_wdm_6x6",
    resolution=20,
    cell_size_x=14.0,
    cell_size_y=14.0,
    source_x=-4.0,
    grid_nx=64,
    grid_ny=64,
    design_region_size_um=6.0,
    design_region_size_x_um=6.0,
    design_region_size_y_um=6.0,
    output_offset_y=2.0,
    monitor_x_in=-3.5,
    monitor_x_out=3.5,
    monitor_span_y_in=2.4,
    monitor_span_y_out=1.4,
    fixed_port_extension_um=0.5,
)

# O/C-band compact WDM counterpart.  The 1310-nm bulk permittivities are
# interpolated linearly in inverse-wavelength squared between the paper's
# 775- and 1550-nm values (ordinary 4.904464833, extraordinary 4.607265369).
# The BEI builder subsequently solves the 300-nm ridge and 150-nm residual-slab
# TE0 indices independently at each wavelength.
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_6x6_1310_1550"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_6x6"],
    name="tfln_xcut_bei_300_150_wdm_6x6_1310_1550",
    objective_wavelengths_um=(1.31, 1.55),
    objective_wavelength_weights=(0.5, 0.5),
    bei_band_wavelengths_um=(1.31, 1.55),
    bei_ordinary_epsilon=(4.904464833051687, 4.873),
    bei_extraordinary_epsilon=(4.607265369150982, 4.585),
    wdm_short_output_port="top",
)

# 12x12-um, native 128x128 topology-grid version of the O/C-band BEI device.
# Keeping the 93.75-nm design pitch of the compact 6x6/64x64 case lets the
# trained convolutional prior transfer without changing the physical feature
# scale.  The +/-2-um ports avoid the excessive bend loss previously observed
# for the historical +/-4-um partial-etch 12x12 platform.
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_12x12_128_1310_1550"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_6x6_1310_1550"],
    name="tfln_xcut_bei_300_150_wdm_12x12_128_1310_1550",
    cell_size_x=32.0,
    cell_size_y=20.0,
    source_x=-8.0,
    monitor_x_in=-7.0,
    # Paper-style output sampling: one micron after the design boundary.
    monitor_x_out=7.0,
    grid_nx=128,
    grid_ny=128,
    design_region_size_um=12.0,
    design_region_size_x_um=12.0,
    design_region_size_y_um=12.0,
    # Two 1-um-wide outputs with a 1-um edge-to-edge gap.
    output_offset_y=1.0,
)

# The 128x128 variables represent a 12x12-um top mask (93.75 nm/pixel).
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_top12x12_128_1310_1550"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_12x12_128_1310_1550"],
    name="tfln_xcut_bei_300_150_wdm_top12x12_128_1310_1550",
    bei_design_reference_plane="top",
    wdm_short_output_port="bottom",
)

# 12x16-um rectangular counterpart for the native 128x192 diffusion prior.
# The propagation length remains 12 um while the transverse design span grows
# to 16 um.  The external ports retain the paper-style 1-um edge-to-edge gap,
# so this is a controlled design-area comparison with the 12x12 platform.
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_12x16_128x192_1310_1550"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_12x12_128_1310_1550"],
    name="tfln_xcut_bei_300_150_wdm_12x16_128x192_1310_1550",
    cell_size_y=24.0,
    grid_nx=128,
    grid_ny=192,
    design_region_size_y_um=16.0,
)

# Short-edge-port rectangular priors.  The public size names are transverse x
# propagation length: model HxW=128x192 maps to Meep x-by-y=192x128, and the
# 128x256 model maps to 256x128.  Both masks are defined at the etched top face.
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_top12x16_128x192_1310_1550"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_top12x12_128_1310_1550"],
    name="tfln_xcut_bei_300_150_wdm_top12x16_128x192_1310_1550",
    cell_size_x=36.0,
    source_x=-10.0,
    monitor_x_in=-9.0,
    monitor_x_out=9.0,
    grid_nx=192,
    grid_ny=128,
    design_region_size_x_um=16.0,
    design_region_size_y_um=12.0,
    model_image_transpose=True,
)

PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_top12x24_128x256_1310_1550"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_top12x12_128_1310_1550"],
    name="tfln_xcut_bei_300_150_wdm_top12x24_128x256_1310_1550",
    cell_size_x=44.0,
    source_x=-14.0,
    monitor_x_in=-13.0,
    monitor_x_out=13.0,
    grid_nx=256,
    grid_ny=128,
    design_region_size_x_um=24.0,
    design_region_size_y_um=12.0,
    model_image_transpose=True,
)

# WDM variant of the original tfln_70 PBS geometry.  Use dataclasses.replace so
# every fabrication/material/cell/port-position setting remains tied to the PBS
# platform; only the requested output width and its matching monitor span differ.
PBS_PLATFORM_CONFIGS["tfln_70_wdm_out1p0"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70"],
    name="tfln_70_wdm_out1p0",
    output_wg_width=1.0,
    monitor_span_y_out=1.4,
    fixed_port_extension_um=0.5,
)

# Full 3-D verification counterpart of the compact BEI platform.  The binary
# mask is interpreted at the etched-region mid-plane and reconstructed with a
# 63-degree physical wall (27 degrees from vertical).  Bulk LN tensors and the
# nondispersive-per-band convention exactly match the BEI optimization model.
PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_6x6_midplane63_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_out1p0"],
    name="tfln_xcut_300_150_wdm_6x6_midplane63_3d",
    resolution=20,
    cell_size_z=4.0,
    grid_nz=8,
    output_offset_y=2.0,
    sidewall_angle_deg=27.0,
    sidewall_reference_plane="midplane",
    crystal_cut="x-cut",
    optic_axis=(0.0, 1.0, 0.0),
    objective_wavelengths_um=(0.775, 1.55),
    objective_wavelength_weights=(0.5, 0.5),
    bei_band_wavelengths_um=(0.775, 1.55),
    bei_ordinary_epsilon=(5.109, 4.873),
    bei_extraordinary_epsilon=(4.752, 4.585),
    bei_cladding_epsilon=2.085,
    bei_sidewall_angle_from_horizontal_deg=63.0,
    banded_bulk_material_enabled=True,
    wdm_short_output_port="bottom",
)

# Full-3D counterpart of the compact 1310/1550-nm BEI platform.  It uses the
# same mid-plane mask, 63-degree physical sidewall, and wavelength-dependent
# bulk tensors as the reduced model so the comparison isolates dimensional
# reduction and vertical-geometry effects.
PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_6x6_1310_1550_midplane63_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_6x6_midplane63_3d"],
    name="tfln_xcut_300_150_wdm_6x6_1310_1550_midplane63_3d",
    objective_wavelengths_um=(1.31, 1.55),
    objective_wavelength_weights=(0.5, 0.5),
    bei_band_wavelengths_um=(1.31, 1.55),
    bei_ordinary_epsilon=(4.904464833051687, 4.873),
    bei_extraordinary_epsilon=(4.607265369150982, 4.585),
    wdm_short_output_port="top",
)

# Full-3D counterpart of the native 12x12 BEI platform.  All in-plane design,
# source, monitor, and port parameters match the reduced platform; only the
# physical 300/150/150-nm stack and 63-degree sidewalls are reconstructed.
PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_12x12_128_1310_1550_midplane63_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_6x6_1310_1550_midplane63_3d"],
    name="tfln_xcut_300_150_wdm_12x12_128_1310_1550_midplane63_3d",
    cell_size_x=32.0,
    cell_size_y=20.0,
    source_x=-8.0,
    monitor_x_in=-7.0,
    monitor_x_out=7.0,
    grid_nx=128,
    grid_ny=128,
    design_region_size_um=12.0,
    design_region_size_x_um=12.0,
    design_region_size_y_um=12.0,
    output_offset_y=1.0,
)

# Full-3D counterpart of the top-mask-defined 12x12 BEI platform.  The supplied
# 128x128 binary mask is the physical top face; the etched ridge expands toward
# the 150-nm slab with the measured 63-degree-from-horizontal sidewall.
PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_top12x12_128_1310_1550_63_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_12x12_128_1310_1550_midplane63_3d"],
    name="tfln_xcut_300_150_wdm_top12x12_128_1310_1550_63_3d",
    sidewall_reference_plane="top",
    wdm_short_output_port="bottom",
)

# 70-degree-from-horizontal (20 degrees from vertical) top-referenced 3-D WDM
# counterpart for the 12x12-um 1310/1550-nm TFLN 300/150/150-nm stack.
PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_top12x12_128_1310_1550_70_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_top12x12_128_1310_1550_63_3d"],
    name="tfln_xcut_300_150_wdm_top12x12_128_1310_1550_70_3d",
    sidewall_angle_deg=20.0,
    bei_sidewall_angle_from_horizontal_deg=70.0,
    sidewall_reference_plane="top",
    wdm_short_output_port="bottom",
)

# Full-vector 3-D FDTD counterparts of the rectangular short-edge BEI runs.
# The diffusion arrays remain HxW and are transposed only at the simulator API.
PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_top12x16_128x192_1310_1550_63_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_top12x12_128_1310_1550_63_3d"],
    name="tfln_xcut_300_150_wdm_top12x16_128x192_1310_1550_63_3d",
    cell_size_x=36.0,
    source_x=-10.0,
    monitor_x_in=-9.0,
    monitor_x_out=9.0,
    grid_nx=192,
    grid_ny=128,
    design_region_size_x_um=16.0,
    design_region_size_y_um=12.0,
    model_image_transpose=True,
)

PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_top12x24_128x256_1310_1550_63_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_top12x12_128_1310_1550_63_3d"],
    name="tfln_xcut_300_150_wdm_top12x24_128x256_1310_1550_63_3d",
    cell_size_x=44.0,
    source_x=-14.0,
    monitor_x_in=-13.0,
    monitor_x_out=13.0,
    grid_nx=256,
    grid_ny=128,
    design_region_size_x_um=24.0,
    design_region_size_y_um=12.0,
    model_image_transpose=True,
)

# Full-etch A/B counterpart of the validated 6x6 X-cut/Z-propagating platform.
# Keep the lateral layout, 70-degree physical sidewall, material orientation,
# ports, and 64x64 design grid unchanged; remove only the 150-nm residual slab
# and extend both the design material and external ridge ports through the full
# 300-nm TFLN film.
PBS_PLATFORM_CONFIGS["tfln_70_xcut_zprop_full_etch"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_xcut_zprop"],
    name="tfln_70_xcut_zprop_full_etch",
    design_region_thickness_um=0.3,
    etch_depth_um=0.3,
    slab_thickness_um=0.0,
    waveguide_thickness_um=0.3,
    # Keep every generated candidate physically connected to the three fixed
    # external ridge ports.  Without this lead-in the MaterialGrid can erase a
    # port at x=+/-3 um, allowing a summed WDM objective to sacrifice one branch
    # by simply disconnecting it.
    fixed_port_extension_um=0.5,
)

# Longer WDM interaction region.  Use 80x60 process pixels so both axes retain
# a 100 nm physical pitch while the diffusion model itself remains 64x64.
PBS_PLATFORM_CONFIGS["tfln_70_wdm_8x6_out1p0"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_out1p0"],
    name="tfln_70_wdm_8x6_out1p0",
    grid_nx=80,
    grid_ny=60,
    design_region_size_x_um=8.0,
    design_region_size_y_um=6.0,
    cell_size_x=16.0,
    source_x=-5.0,
    monitor_x_in=-4.5,
    monitor_x_out=4.5,
    fixed_port_extension_um=1.0,
)

# Compact 6x6 WDM region followed by fixed output mode adapters.  Monitors sit
# one micron after the taper in uniform 1.0 um output waveguides.
PBS_PLATFORM_CONFIGS["tfln_70_wdm_6x6_taper_out1p0"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_out1p0"],
    name="tfln_70_wdm_6x6_taper_out1p0",
    cell_size_x=18.0,
    monitor_x_out=6.0,
    fixed_port_extension_um=1.0,
    output_interface_width_um=1.5,
    output_taper_length_um=2.0,
)

# Different design-side apertures break the top/bottom mirror degeneracy, while
# both fixed tapers terminate in the same 1.0 um output waveguide.
PBS_PLATFORM_CONFIGS["tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_6x6_taper_out1p0"],
    name="tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0",
    output_top_interface_width_um=1.25,
    output_bottom_interface_width_um=1.45,
)

# Same 6x6 taper geometry, but the partial-etch slab is truncated laterally to
# kill slab-mode leakage.  The 150 nm slab still sits under the design region
# and all port leads (preserving waveguide mode compatibility), but outside the
# confinement width the cell defaults to SiO2 cladding, forming an effective
# etch trench.  7.0 um covers y in [-3.5, 3.5]: the 6 um design region plus
# ~0.8 um margin beyond the outermost taper interface (y ~ +/-2.7).
PBS_PLATFORM_CONFIGS["tfln_70_wdm_6x6_taper_if1p25_1p45_slabconf7"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0"],
    name="tfln_70_wdm_6x6_taper_if1p25_1p45_slabconf7",
    slab_confinement_width_um=7.0,
)

# Wider slab (8.0 um, y in [-4, 4]) for a gentler confinement boundary when the
# tighter 7 um variant causes excessive scattering at the trench edge.
PBS_PLATFORM_CONFIGS["tfln_70_wdm_6x6_taper_if1p25_1p45_slabconf8"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0"],
    name="tfln_70_wdm_6x6_taper_if1p25_1p45_slabconf8",
    slab_confinement_width_um=8.0,
)

# --- 12x12 WDM platform ---------------------------------------------------
# Larger design region (12 um x 12 um) on the same 64x64 diffusion grid, giving
# a 187.5 nm physical pitch (still sub-wavelength at 1310/1550 nm in TFLN).
# The larger area provides more routing freedom for wavelength separation.
#
# Geometry layout (top view, x = propagation, y = transverse):
#
#   x=-8   x=-7      x=-6            x=+6            x=+12      x=+14
#   src    mon_in    ┌── design ──┐   straight 1.0    mon_out    PML
#   (1.0)            │ 12 x 12 um │   ──→ 1.0        (1.0)
#   y=0              │  (64x64)   │   y=+4 top / y=-4 bottom
#                    │            │
#                    │ y=+4: top  │
#                    │ y=-4: bot  │
#                    └────────────┘
#
# Output ports: y = +/-4.0 (8 um centre-to-centre, 6 um inner-edge gap with
# 1.0 um waveguides).  The fixed taper has been removed: design region, fixed
# lead-ins and external ridges all share the same 1.0-um top width, so the
# external ridge waveguides now meet the MaterialGrid directly (the fixed port
# extension keeps the lead-in connected).  The historical platform name is
# retained for script compatibility.
# Slab is laterally confined to 14 um (y in [-7, 7]) to suppress slab-mode
# leakage into the PML, leaving a 1 um cladding trench on each side.
# Monitor at x=+12 gives 2 um of straight waveguide after the design region
# for mode stabilization and 2 um clearance to the PML.
PBS_PLATFORM_CONFIGS["tfln_70_wdm_12x12_taper_if1p8_2p2_out1p0"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_6x6_taper_out1p0"],
    name="tfln_70_wdm_12x12_taper_if1p8_2p2_out1p0",
    design_region_size_um=12.0,
    cell_size_x=32.0,
    cell_size_y=20.0,
    source_x=-8.0,
    monitor_x_in=-7.0,
    monitor_x_out=12.0,
    output_offset_y=4.0,
    output_interface_width_um=1.0,
    output_top_interface_width_um=1.0,
    output_bottom_interface_width_um=1.0,
    output_taper_length_um=0.0,
    slab_confinement_width_um=14.0,
    snap_padded_design_extent_to_fdtd_grid=True,
)

# 12x12 WDM with reduced transverse port offset (Option A).  The +/-4.0 um
# offset of the base 12x12 platform forces a minimum S-bend radius of only
# ~7 um over the 12 um interaction length -- too tight for the weakly-confined
# 150 nm partial-etch TFLN ridge, so simple waveguide routing radiates away
# (verified: 99.9% of S-bend power lost).  Dropping the offset to 2.0 um (the
# same 4 um centre-to-centre port separation as the validated 6x6 WDM) relaxes
# the minimum bend radius to ~15 um, bringing continuous routing back into the
# low-loss regime while keeping the 64x64 grid and the large design region for
# wavelength-selective structures.  Port positions, monitors and the sidewall
# margin bridge all adapt automatically via get_transverse_port_layout.
PBS_PLATFORM_CONFIGS["tfln_70_wdm_12x12_out1p0_off2p0"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_12x12_taper_if1p8_2p2_out1p0"],
    name="tfln_70_wdm_12x12_out1p0_off2p0",
    output_offset_y=2.0,
)

# Boundary-proximity CONTROL variant of the off2p0 platform.  Identical source,
# monitor, design-region and port coordinates; only the electromagnetic cell is
# enlarged so every PML is pushed further away.  Distances (um):
#   source -> -x PML        6 -> 10
#   out monitor -> +x PML   2 -> 6
#   slab edge -> y PML      1 -> 5   (trench widens, slab stays at +/-7)
# If the all-ones forward transmission changes vs the normal-cell baseline, the
# boundary is implicated; if it stays ~the same, boundary reflections are ruled
# out as the cause of the low output.
PBS_PLATFORM_CONFIGS["tfln_70_wdm_12x12_out1p0_off2p0_bigcell"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_12x12_out1p0_off2p0"],
    name="tfln_70_wdm_12x12_out1p0_off2p0_bigcell",
    cell_size_x=40.0,
    cell_size_y=28.0,
)

# 12-um-wide TFLN WDM with a longer propagation axis and uniform 1-um ports.
# The 16-um interaction length gives the topology four propagation microns per
# micron of transverse displacement from the centred input to the y=+/-4-um
# outputs.  This is a gentler routing envelope than the square 12x12 region and
# avoids inserting a fixed mode adapter: all three waveguides meet the design
# boundary at the same 1.0-um top width used at the source and monitors.
#
# The native optimisation/diffusion grid is 400x300, giving square 40-nm design
# pixels over the full 16x12-um region.  Unlike the lower-resolution platforms,
# this platform is intended to consume a native 400x300 diffusion sample with
# no spatial upsampling before the electromagnetic solve.
#
# Geometry layout (top view, x = propagation, y = transverse):
#
#   x=-10  x=-9       x=-8                 x=+8       x=+12   x=+14
#   src    mon_in     ┌─── design ─────────┐  straight    mon    PML
#   1 um               │ 16 x 12 um, 400x300 │  1-um WGs
#                      │ input y=0             │
#                      │ outputs y=+/-4 um     │
#                      └──────────────────────┘
PBS_PLATFORM_CONFIGS["tfln_70_wdm_16x12_out1p0"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_12x12_taper_if1p8_2p2_out1p0"],
    name="tfln_70_wdm_16x12_out1p0",
    # Meep expresses resolution in cells/um: 25 cells/um = 40 nm Yee cells,
    # matching the native 40 nm optimisation/diffusion pixel pitch.
    resolution=25,
    # First optimisation stage: a physical 90-degree (vertical) sidewall.  This
    # is encoded as 0 degrees from vertical and uses an exact differentiable
    # extrusion.  Restore 20 degrees here only for the later 70-degree physical
    # sidewall refinement, together with its differentiable process mapping.
    sidewall_angle_deg=0.0,
    grid_nx=400,
    grid_ny=300,
    design_region_size_x_um=16.0,
    design_region_size_y_um=12.0,
    input_wg_width=1.0,
    output_wg_width=1.0,
    output_interface_width_um=1.0,
    output_top_interface_width_um=1.0,
    output_bottom_interface_width_um=1.0,
    output_taper_length_um=0.0,
    source_x=-10.0,
    monitor_x_in=-9.0,
    monitor_x_out=12.0,
)

# Native 64x64 AdjointDiffusion WDM platform.  This restores the spatial model
# used by the original Korean implementation while retaining the scientifically
# audited first-stage TFLN geometry: a 12x12-um inverse-design region, vertical
# (90-degree physical) sidewalls, uniform 1-um input/output interfaces, and a
# 40-nm Yee grid.  The electromagnetic cell remains larger than 12x12 um to
# accommodate source/monitor lead-ins and PML; only the optimisable footprint is
# 12x12 um.
PBS_PLATFORM_CONFIGS["tfln_70_wdm_12x12_out1p0_vertical90_64"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_12x12_taper_if1p8_2p2_out1p0"],
    name="tfln_70_wdm_12x12_out1p0_vertical90_64",
    resolution=25,
    sidewall_angle_deg=0.0,
    grid_nx=64,
    grid_ny=64,
    design_region_size_x_um=12.0,
    design_region_size_y_um=12.0,
    input_wg_width=1.0,
    output_wg_width=1.0,
    output_interface_width_um=1.0,
    output_top_interface_width_um=1.0,
    output_bottom_interface_width_um=1.0,
    output_taper_length_um=0.0,
    fixed_port_extension_um=1.0,
)

# Same 12x12-um first-stage WDM geometry, but with the crystal orientation used
# by the validated X-cut/Z-propagating splitter.  The Meep propagation axis is
# lab x, so crystal-Z propagation places the extraordinary optic axis along lab
# x.  Quasi-TE remains Ey and therefore sees the ordinary index.  All geometry,
# film/etch/slab thicknesses, claddings, ports and discretization are inherited
# unchanged from the Y-propagating platform above.
PBS_PLATFORM_CONFIGS["tfln_70_wdm_12x12_out1p0_vertical90_64_xcut_zprop"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70_wdm_12x12_out1p0_vertical90_64"],
    name="tfln_70_wdm_12x12_out1p0_vertical90_64_xcut_zprop",
    crystal_cut="x-cut-z-prop",
    optic_axis=(1.0, 0.0, 0.0),
)

# 600-nm X-cut TFLN (Y-propagating) 3-D PBS platform.  Increasing the film from
# 300 nm (150/150) to 600 nm (400-nm etch / 200-nm slab) raises the 1550-nm TM0
# ridge confinement margin over the residual slab TE0 from +0.0046 to +0.2282,
# eliminating chronic TM slab-mode leakage while keeping integer 50-nm Yee grid
# alignment at resolution=20 and bridging fixed port lead-ins across the 70-deg
# sidewall flare margin.
PBS_PLATFORM_CONFIGS["tfln_xcut_600_pbs"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_70"],
    name="tfln_xcut_600_pbs",
    resolution=20,
    cell_size_x=14.0,
    cell_size_y=14.0,
    cell_size_z=4.6,
    source_x=-4.2,
    source_span_y=2.4,
    source_span_z=2.2,
    design_region_size_um=6.0,
    design_region_thickness_um=0.40,
    film_thickness_um=0.60,
    etch_depth_um=0.40,
    slab_thickness_um=0.20,
    top_cladding_thickness_um=2.0,
    bottom_cladding_thickness_um=2.0,
    input_wg_width=1.0,
    output_wg_width=1.2,
    waveguide_thickness_um=0.40,
    output_offset_y=1.6,
    monitor_x_in=-3.6,
    monitor_x_out=3.6,
    monitor_span_y_in=2.4,
    monitor_span_y_out=1.8,
    monitor_span_z=2.2,
    fixed_port_extension_um=0.5,
    slab_confinement_width_um=8.0,
    snap_padded_design_extent_to_fdtd_grid=True,
    crystal_cut="x-cut",
    sidewall_angle_deg=20.0,
    optic_axis=(0.0, 1.0, 0.0),
    pml_x=2.0,
    pml_y=2.0,
    pml_z=1.0,
)

# 600-nm X-cut TFLN Z-propagating (optic_axis=(1,0,0)) PBS family.  Rotating
# propagation 90 deg from Y-prop to Z-prop on the same 600-nm X-cut wafer
# avoids cancellation between geometric and material birefringence: unetched
# |n_TE - n_TM| grows 7.3x (0.0114 -> 0.0827, beat length L_pi ~ 9.4 um) while
# preserving a +0.253 TM0 confinement margin over the 200-nm residual slab TE0.
PBS_PLATFORM_CONFIGS["tfln_xcut_zprop_600_pbs_3d_6x6"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_600_pbs"],
    name="tfln_xcut_zprop_600_pbs_3d_6x6",
    crystal_cut="x-cut-z-prop",
    optic_axis=(1.0, 0.0, 0.0),
    sidewall_reference_plane="top",
    cross_weight=1.2,
    default_max_run_time=80.0,
)

PBS_PLATFORM_CONFIGS["tfln_xcut_zprop_600_pbs_2d_6x6"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_zprop_600_pbs_3d_6x6"],
    name="tfln_xcut_zprop_600_pbs_2d_6x6",
    simulation_dim=2,
    cell_size_z=0.0,
    grid_nz=1,
    design_region_thickness_um=0.0,
    waveguide_thickness_um=0.0,
    source_span_z=0.0,
    monitor_span_z=0.0,
    pml_z=None,
    slab_confinement_width_um=None,
    snap_padded_design_extent_to_fdtd_grid=False,
    effective_index_2d_enabled=True,
    two_dimensional_te_in_plane=True,
    bei_design_reference_plane="top",
    default_max_run_time=80.0,
)

# Primary 12x12-um (128x128, 93.75 nm/px) 600-nm X-cut Z-prop PBS pair: the
# 12-um interaction length exceeds one polarization beat length (9.4 um) and
# matches the cross-scale 128x128 diffusion prior pitch.
PBS_PLATFORM_CONFIGS["tfln_xcut_zprop_600_pbs_3d_12x12_128"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_zprop_600_pbs_3d_6x6"],
    name="tfln_xcut_zprop_600_pbs_3d_12x12_128",
    cell_size_x=24.0,
    cell_size_y=18.0,
    cell_size_z=4.6,
    source_x=-8.0,
    monitor_x_in=-7.0,
    monitor_x_out=7.0,
    grid_nx=128,
    grid_ny=128,
    grid_nz=8,
    design_region_size_um=12.0,
    design_region_size_x_um=12.0,
    design_region_size_y_um=12.0,
    input_wg_width=1.0,
    output_wg_width=1.2,
    output_offset_y=1.6,
    fixed_port_extension_um=0.5,
    slab_confinement_width_um=14.0,
    default_max_run_time=100.0,
)

PBS_PLATFORM_CONFIGS["tfln_xcut_zprop_600_pbs_2d_12x12_128"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_zprop_600_pbs_3d_12x12_128"],
    name="tfln_xcut_zprop_600_pbs_2d_12x12_128",
    simulation_dim=2,
    cell_size_z=0.0,
    grid_nz=1,
    design_region_thickness_um=0.0,
    waveguide_thickness_um=0.0,
    source_span_z=0.0,
    monitor_span_z=0.0,
    pml_z=None,
    slab_confinement_width_um=None,
    snap_padded_design_extent_to_fdtd_grid=False,
    effective_index_2d_enabled=True,
    two_dimensional_te_in_plane=True,
    bei_design_reference_plane="top",
    default_max_run_time=100.0,
)

# 1550-nm single-wavelength X-cut TFLN 50:50 power-splitter platforms (2-D BEI
# fast topology generation and matching 3-D full-vector FDTD counterpart).
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_splitter_6x6_1550"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm_6x6_1310_1550"],
    name="tfln_xcut_bei_300_150_splitter_6x6_1550",
    objective_wavelengths_um=(1.55,),
    objective_wavelength_weights=(1.0,),
)

PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_splitter_6x6_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm_6x6_1310_1550_midplane63_3d"],
    name="tfln_xcut_300_150_splitter_6x6_3d",
    objective_wavelengths_um=(1.55,),
    objective_wavelength_weights=(1.0,),
    slab_confinement_width_um=8.0,
    snap_padded_design_extent_to_fdtd_grid=True,
)

# 48x48-um 4-channel X-cut TFLN WDM (400 nm film / 200 nm etch / 200 nm slab,
# 70-deg sidewall, TE0, 1530 / 1550 / 1570 / 1590 nm).  Stays strictly below
# the vertical TE1 cutoff (~456.6 nm for SiO2 cladding at 1530 nm).
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_400_200_wdm4_48x48"] = PBSPlatformConfig(
    name="tfln_xcut_bei_400_200_wdm4_48x48",
    simulation_dim=2,
    cladding_index=1.0,
    resolution=15,
    cell_size_x=58.0,
    cell_size_y=56.0,
    cell_size_z=0.0,
    pml_thickness=2.0,
    pml_x=2.0,
    pml_y=2.0,
    source_x=-26.0,
    source_span_y=2.4,
    source_span_z=0.0,
    grid_nx=480,
    grid_ny=480,
    grid_nz=1,
    design_region_size_um=48.0,
    design_region_size_x_um=48.0,
    design_region_size_y_um=48.0,
    design_region_thickness_um=0.0,
    film_thickness_um=0.40,
    etch_depth_um=0.20,
    slab_thickness_um=0.20,
    input_wg_width=0.80,
    output_wg_width=0.80,
    waveguide_thickness_um=0.0,
    output_offset_y=9.0,
    output_port_ys_um=(9.0, 3.0, -3.0, -9.0),
    monitor_x_in=-25.0,
    monitor_x_out=25.0,
    monitor_span_y_in=2.4,
    monitor_span_y_out=2.4,
    monitor_span_z=0.0,
    fixed_port_extension_um=0.6,
    dominant_field_te="Ey",
    dominant_field_tm="Ez",
    crystal_cut="x-cut-bei",
    sidewall_angle_deg=20.0,  # 70 deg from horizontal == 20 deg from vertical
    optic_axis=(0.0, 1.0, 0.0),
    objective_wavelengths_um=(1.53, 1.55, 1.57, 1.59),
    objective_wavelength_weights=(0.25, 0.25, 0.25, 0.25),
    bei_enabled=True,
    bei_band_wavelengths_um=(1.53, 1.55, 1.57, 1.59),
    bei_ordinary_epsilon=(4.89201, 4.88906, 4.88608, 4.88306),
    bei_extraordinary_epsilon=(4.57154, 4.56925, 4.56693, 4.56459),
    bei_cladding_epsilon=2.085,
    bei_sidewall_angle_from_horizontal_deg=70.0,
    bei_design_reference_plane="top",
    sidewall_reference_plane="top",
    two_dimensional_te_in_plane=True,
    default_max_run_time=280.0,
)

PBS_PLATFORM_CONFIGS["tfln_xcut_400_200_wdm4_48x48_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_400_200_wdm4_48x48"],
    name="tfln_xcut_400_200_wdm4_48x48_3d",
    simulation_dim=3,
    cladding_index=1.44395,
    resolution=10,
    cell_size_z=4.0,
    grid_nz=8,
    design_region_thickness_um=0.20,
    waveguide_thickness_um=0.20,
    top_cladding_thickness_um=1.6,
    bottom_cladding_thickness_um=1.6,
    source_span_z=2.0,
    monitor_span_z=2.0,
    pml_z=1.0,
    slab_confinement_width_um=50.0,
    snap_padded_design_extent_to_fdtd_grid=True,
    bei_enabled=False,
    two_dimensional_te_in_plane=False,
    banded_bulk_material_enabled=True,
    crystal_cut="x-cut",
    loss_db_per_cm=0.2,
)

# 48x48-um 4-channel X-cut TFLN WDM (300 nm film / 150 nm etch / 150 nm slab,
# 70-deg sidewall, TE0, 1530 / 1550 / 1570 / 1590 nm) — apples-to-apples twin of
# the 400/200 nm platforms for direct 3D gpmeep optimization.
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm4_48x48"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_400_200_wdm4_48x48"],
    name="tfln_xcut_bei_300_150_wdm4_48x48",
    film_thickness_um=0.30,
    etch_depth_um=0.15,
    slab_thickness_um=0.15,
)

PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm4_48x48_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_400_200_wdm4_48x48_3d"],
    name="tfln_xcut_300_150_wdm4_48x48_3d",
    film_thickness_um=0.30,
    etch_depth_um=0.15,
    slab_thickness_um=0.15,
    design_region_thickness_um=0.15,
    waveguide_thickness_um=0.15,
    top_cladding_thickness_um=1.85,
    bottom_cladding_thickness_um=1.85,
)

# Same-area (2304 um2) rectangular 64x36-um X-cut TFLN WDM (300/150/150 nm,
# 70-deg sidewall, TE0, 1530 / 1550 / 1570 / 1590 nm) for longer dispersive
# path length and gentler S-bend curvature under 220/300 nm DRC.
PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm4_64x36"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_bei_300_150_wdm4_48x48"],
    name="tfln_xcut_bei_300_150_wdm4_64x36",
    cell_size_x=74.0,
    cell_size_y=44.0,
    source_x=-34.0,
    monitor_x_in=-33.0,
    monitor_x_out=33.0,
    grid_nx=640,
    grid_ny=360,
    design_region_size_um=64.0,
    design_region_size_x_um=64.0,
    design_region_size_y_um=36.0,
    default_max_run_time=340.0,
)

PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm4_64x36_3d"] = replace(
    PBS_PLATFORM_CONFIGS["tfln_xcut_300_150_wdm4_48x48_3d"],
    name="tfln_xcut_300_150_wdm4_64x36_3d",
    cell_size_x=74.0,
    cell_size_y=44.0,
    source_x=-34.0,
    monitor_x_in=-33.0,
    monitor_x_out=33.0,
    grid_nx=640,
    grid_ny=360,
    design_region_size_um=64.0,
    design_region_size_x_um=64.0,
    design_region_size_y_um=36.0,
    slab_confinement_width_um=38.0,
    default_max_run_time=300.0,
)


def get_pbs_platform_config(platform: str = "soi") -> PBSPlatformConfig:
    platform_key = (platform or "soi").lower()
    if platform_key not in PBS_PLATFORM_CONFIGS:
        supported = ", ".join(sorted(PBS_PLATFORM_CONFIGS))
        raise ValueError(
            f"Unsupported PBS platform '{platform}'. Supported platforms: {supported}."
        )
    return PBS_PLATFORM_CONFIGS[platform_key]
