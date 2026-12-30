import matplotlib.pyplot as plt

import pickle
import os
import numpy as np
from .pbs_builder import (
    build_pbs_input_reflection_ports,
    build_pbs_output_mode_mismatch_ports,
    build_pbs_ports,
    build_pbs_simulation,
)
from .pbs_builder import get_monitor_volume, get_transverse_port_layout, select_pol_band
from .pbs_builder import (
    get_fixed_port_mask,
    get_objective_wavelengths,
    project_design_gradient_to_structure,
)
from .pbs_platform import get_pbs_platform_config
from .guidance_utils import (
    PBS_SELECTION_METRIC,
    WDM_SELECTION_METRIC,
    pbs_worst_margin,
    wdm_worst_margin,
)

# Per-step PBS metric breakdown (TE/TM desired/cross), populated by pbs_sim each
# call so the sampling loop can log it without changing pbs_sim's return signature.
LAST_PBS_METRICS = {}

# Define global lists


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["figure.figsize"] = (3.5,3.5)

params = {
    'axes.labelsize':12, # label 폰트 크기
    'axes.titlesize':12, # 타이틀 폰트 크기
    'xtick.labelsize':10, # x 축 tick label 폰트 크기
    'ytick.labelsize':10, # y 축 tick label 폰트 크기 
    'xtick.direction': 'in', # 눈금 표시 방향 (in, out, inout)
    'ytick.direction': 'in', # 눈금 표시 방향 (in, out, inout)
    'lines.markersize': 3, # 마커 사이즈
    'axes.titlepad': 6, # 타이틀과 그래프 사이의 간격
    'axes.labelpad': 4, # 축 label과 그래프 사이의 간격
    'font.size': 12, # font 크기
    #'font.sans-serif': 'Arial', # font 설정
    'figure.dpi': 300, # 해상도, vector그래픽의 경우 dpi에 상관없이 깔끔하게 출력됨
    'figure.autolayout': True, # 레이아웃 자동 설정 (그래프의 모든 요소가 figure 내부에 들어가도록 설정)
    'xtick.top': True, # 그래프 위쪽 x축 눈금 표시
    'ytick.right': True, # 그래프 오른쪽 y축 눈금 표시
    'xtick.major.size': 2, # x축 눈금의 길이
    'ytick.major.size': 2, # y축 눈금의 길이
}


def _scheduled_float_from_env(schedule_env, default_value, step):
    """Piecewise-constant float schedule from "0:0.5,16:1.0,32:1.5"."""
    schedule_text = os.environ.get(schedule_env, "").strip()
    if not schedule_text:
        return float(default_value), ""

    chosen_step = None
    chosen_value = float(default_value)
    for part in schedule_text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            start_text, value_text = part.split(":", 1)
            start = int(float(start_text.strip()))
            value = float(value_text.strip())
        except ValueError:
            print(f"[polarizer] WARNING: ignoring malformed {schedule_env} entry '{part}'")
            continue
        if step >= start and (chosen_step is None or start >= chosen_step):
            chosen_step = start
            chosen_value = value

    return chosen_value, schedule_text


def _polarizer_selection_fom(
    pass_top,
    pass_bottom,
    reject_top,
    reject_bottom,
    reject_reflection,
    reject_weight,
    reflect_weight,
    pass_weight,
    te_dump_weight,
    tm_dump_weight,
    use_dump_port,
):
    """Comparable polarizer score evaluated with fixed selection weights."""
    score = float(pass_weight) * float(pass_top)
    score -= float(reject_weight) * float(reject_top)
    score -= float(reflect_weight) * float(reject_reflection)
    if use_dump_port:
        score -= float(te_dump_weight) * float(pass_bottom)
        score += float(tm_dump_weight) * float(reject_bottom)
    return score


def _softmin_two(branch_a, branch_b, tau, sum_weight=0.0):
    """Stable, zero-referenced two-branch soft minimum and its derivatives.

    Adding ``tau * log(2)`` removes the otherwise arbitrary ``-tau*log(2)``
    offset.  This leaves every gradient unchanged while making a pair of zero
    margins report a zero soft-min score, so runs with different ``tau`` values
    remain interpretable.
    """
    tau = float(tau)
    if tau <= 0.0:
        raise ValueError(f"soft-min tau must be positive, got {tau}")
    a = float(branch_a)
    b = float(branch_b)
    logits = np.asarray([-a / tau, -b / tau], dtype=float)
    shift = float(np.max(logits))
    exp_logits = np.exp(logits - shift)
    probs = exp_logits / np.sum(exp_logits)
    softmin = -tau * (shift + np.log(np.sum(exp_logits))) + tau * np.log(2.0)
    score = softmin + float(sum_weight) * (a + b)
    return float(score), float(probs[0] + sum_weight), float(probs[1] + sum_weight)


def _paper_minimax_channel_score(
    array_module,
    desired_trans,
    cross_trans,
    target_error_scale,
    crosstalk_scale,
    tau,
):
    """Differentiable, normalized version of the paper's minimax FOM.

    The paper minimizes the worst member of ``1 - T_target`` and
    ``T_crosstalk`` over every sampled wavelength.  Diffusion guidance needs a
    smooth scalar objective to maximize, so this returns the negative smooth
    maximum of those errors.  Normalizing the two error families prevents the
    target-transmission deficiency from hiding the crosstalk gradient while
    transmission is still around 50 percent.
    """
    target_error_scale = float(target_error_scale)
    crosstalk_scale = float(crosstalk_scale)
    tau = float(tau)
    if target_error_scale <= 0.0:
        raise ValueError("WDM_PAPER_TARGET_ERROR_SCALE must be positive.")
    if crosstalk_scale <= 0.0:
        raise ValueError("WDM_PAPER_CROSSTALK_SCALE must be positive.")
    if tau <= 0.0:
        raise ValueError("WDM_PAPER_SMOOTHMAX_TAU must be positive.")

    desired = array_module.reshape(desired_trans, (-1,))
    crosstalk = array_module.reshape(cross_trans, (-1,))
    errors = array_module.concatenate(
        (
            (1.0 - desired) / target_error_scale,
            crosstalk / crosstalk_scale,
        )
    )
    logits = errors / tau
    shift = array_module.max(logits)
    smooth_max = tau * (
        shift
        + array_module.log(array_module.sum(array_module.exp(logits - shift)))
        - array_module.log(float(errors.size))
    )
    return -smooth_max


def _wdm_curriculum_weights(
    step,
    warmup_step,
    strict_step,
    final_cross,
    final_reflect,
    final_higher_mode,
    final_throughput,
    start_cross=0.0,
    start_reflect=0.0,
    start_higher_mode=0.0,
    start_throughput=1.0,
):
    """Return smooth WDM objective weights for throughput-first optimization."""
    step = int(step)
    warmup_step = int(warmup_step)
    strict_step = int(strict_step)
    if warmup_step < 1:
        raise ValueError("WDM curriculum warmup step must be at least 1.")
    if strict_step <= warmup_step:
        raise ValueError("WDM curriculum strict step must follow the warmup step.")

    if step <= warmup_step:
        progress = 0.0
        stage = "throughput_warmup"
    elif step >= strict_step:
        progress = 1.0
        stage = "strict"
    else:
        progress = (step - warmup_step) / float(strict_step - warmup_step)
        stage = "constraint_ramp"

    def interpolate(start, final):
        return float(start) + progress * (float(final) - float(start))

    return {
        "stage": stage,
        "progress": float(progress),
        "cross_weight": interpolate(start_cross, final_cross),
        "reflect_weight": interpolate(start_reflect, final_reflect),
        "higher_mode_weight": interpolate(start_higher_mode, final_higher_mode),
        "throughput_weight": interpolate(start_throughput, final_throughput),
    }


def _validate_fixed_wdm_configuration(
    objective_mode, curriculum_enabled, gradient_balance
):
    """Reject settings that would make a nominally fixed FOM step-dependent."""
    if objective_mode != "fixed":
        return
    if curriculum_enabled:
        raise ValueError(
            "WDM_OBJECTIVE=fixed requires WDM_CURRICULUM=False so the scalar "
            "FOM is identical at every diffusion step."
        )
    if gradient_balance != "sum":
        raise ValueError(
            "WDM_OBJECTIVE=fixed requires WDM_GRADIENT_BALANCE=sum; normalized "
            "or PCGrad combinations are not the derivative of the logged FOM."
        )


def _combine_wdm_channel_gradients(short_grad, long_grad, mode="sum"):
    """Combine two channel gradients without allowing one norm to dominate.

    ``unit_pcgrad`` first gives both wavelength objectives equal directional
    influence, then symmetrically removes conflicting components.  The returned
    vector is rescaled to an ordinary gradient magnitude so callers that do not
    apply their own normalization retain a sensible step scale.
    """
    short_grad = np.asarray(short_grad, dtype=float)
    long_grad = np.asarray(long_grad, dtype=float)
    if short_grad.shape != long_grad.shape:
        raise ValueError(
            "WDM channel gradients must have matching shapes, got "
            f"{short_grad.shape} and {long_grad.shape}."
        )

    mode = (mode or "sum").strip().lower()
    supported = {"sum", "unit", "unit_pcgrad"}
    if mode not in supported:
        raise ValueError(
            f"WDM_GRADIENT_BALANCE must be one of {sorted(supported)}, got {mode!r}."
        )

    short_flat = short_grad.reshape(-1)
    long_flat = long_grad.reshape(-1)
    short_norm = float(np.linalg.norm(short_flat))
    long_norm = float(np.linalg.norm(long_flat))
    norm_product = short_norm * long_norm
    raw_dot = float(np.dot(short_flat, long_flat))
    raw_cosine = raw_dot / norm_product if norm_product > 1e-30 else 0.0

    if mode == "sum":
        combined = short_grad + long_grad
    else:
        short_unit = (
            short_grad / short_norm if short_norm > 1e-15 else np.zeros_like(short_grad)
        )
        long_unit = (
            long_grad / long_norm if long_norm > 1e-15 else np.zeros_like(long_grad)
        )
        if mode == "unit_pcgrad" and short_norm > 1e-15 and long_norm > 1e-15:
            unit_dot = float(
                np.dot(short_unit.reshape(-1), long_unit.reshape(-1))
            )
            if unit_dot < 0.0:
                original_short = short_unit
                original_long = long_unit
                short_unit = original_short - unit_dot * original_long
                long_unit = original_long - unit_dot * original_short
        combined = short_unit + long_unit
        combined_norm = float(np.linalg.norm(combined.reshape(-1)))
        target_norm = 0.5 * (short_norm + long_norm)
        if combined_norm > 1e-15 and target_norm > 0.0:
            combined = combined * (target_norm / combined_norm)

    combined_flat = combined.reshape(-1)
    return combined, {
        "mode": mode,
        "short_norm": short_norm,
        "long_norm": long_norm,
        "combined_norm": float(np.linalg.norm(combined_flat)),
        "raw_cosine": float(raw_cosine),
        "short_progress_dot": float(np.dot(combined_flat, short_flat)),
        "long_progress_dot": float(np.dot(combined_flat, long_flat)),
    }


def _parse_pbs_band_wavelengths(env_value):
    """Parse comma-separated wavelengths in um and return descending wavelengths + ascending frequencies."""
    text = (env_value or "").strip()
    if not text:
        return (), ()
    wavelengths = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        wl = float(token)
        if wl <= 0.0:
            raise ValueError(f"PBS_BAND_WAVELENGTHS_UM entries must be positive, got {wl}.")
        wavelengths.append(wl)
    if not wavelengths:
        return (), ()
    wavelengths = sorted(wavelengths, reverse=True)
    frequencies = tuple(1.0 / wl for wl in wavelengths)
    return tuple(wavelengths), frequencies


def _sum_wdm_frequency_gradients(gradient, frequency_count):
    """Collapse Meep's design-parameter by frequency gradient matrix."""
    gradient = np.asarray(gradient, dtype=float)
    frequency_count = int(frequency_count)
    if frequency_count < 1:
        raise ValueError("WDM frequency count must be at least 1.")
    if frequency_count == 1:
        return np.squeeze(gradient)
    if gradient.shape[-1] != frequency_count:
        raise ValueError(
            "Expected the final WDM gradient axis to contain "
            f"{frequency_count} frequencies, got shape {gradient.shape}."
        )
    return np.sum(gradient, axis=-1)


def _wdm_channel_terms(
    array_module,
    source_coef,
    desired_coef,
    cross_coef,
    reflect_coeffs,
    higher_mode_coeffs,
    desired_weight,
    cross_weight,
    reflect_weight,
    higher_mode_weight,
):
    """Return differentiable WDM powers and the mode-aware branch margin."""
    denom = source_coef + 1e-12
    desired_trans = array_module.abs(desired_coef / denom) ** 2
    cross_trans = array_module.abs(cross_coef / denom) ** 2
    if not isinstance(reflect_coeffs, (list, tuple)):
        reflect_coeffs = [reflect_coeffs]
    reflection = array_module.zeros_like(desired_trans)
    for coefficient in reflect_coeffs:
        reflection = reflection + array_module.abs(coefficient / denom) ** 2
    higher_mode_trans = array_module.zeros_like(desired_trans)
    for coefficient in higher_mode_coeffs:
        higher_mode_trans = (
            higher_mode_trans
            + array_module.abs(coefficient / denom) ** 2
        )
    margin = (
        desired_weight * desired_trans
        - cross_weight * cross_trans
        - reflect_weight * reflection
        - higher_mode_weight * higher_mode_trans
    )
    return (
        desired_trans,
        cross_trans,
        reflection,
        higher_mode_trans,
        margin,
    )

# Save the lists to a file

def save_lists(new_red_list, new_blue_list, new_green_list):
    # Load existing data if file exists
    if os.path.exists('lists.pkl'):
        with open('lists.pkl', 'rb') as f:
            red_list, blue_list, green_list = pickle.load(f)
    else:
        # If file does not exist, initialize empty lists
        red_list, blue_list, green_list = [], [], []

    # Append new data to existing lists
    red_list += new_red_list
    blue_list += new_blue_list
    green_list += new_green_list

    # Save the updated lists back to the pickle file
    with open('lists.pkl', 'wb') as f:
        pickle.dump((red_list, blue_list, green_list), f)


def CIS_sim(struct_np, t, exp_name, prop_dir ='',
                save_inter=False, interval=10, flag_last=False):
    import numpy as np
    import meep as mp
    import meep.adjoint as mpa
    import autograd.numpy as npa
    import numpy as npa
    import os
    import matplotlib.pyplot as plt
    struct_np [struct_np > 1] = 1
    struct_np [struct_np < 0 ] = 0

    # print(struct_np)
    red_list = []
    blue_list = []
    green_list = []

    mp.verbosity(1)
    Air = mp.Medium(index=1.0)
    SiN = mp.Medium(epsilon=4)
    SiO2 = mp.Medium(epsilon=2.1)
    SiPD = mp.Medium(epsilon=5)


    um_scale = 1
    resolution = 21

    design_region_width = 3 # 디자인 영역 너비
    design_region_height = 3 # 디자인 영역 높이
    gapop = 0 ####################################################################################################
    air_gap = 0
    dti = 0.4
    subpixelsize = design_region_width/3 - dti
    if gapop == 1:
        air_gap = dti/2
    PDsize = 2
    Lpml = 0.5 # PML 영역 크기
    Sourcespace = 2

    Sx = design_region_width
    Sy = PDsize + design_region_height + Sourcespace + Lpml
    cell_size = mp.Vector3(Sx, Sy)

    pml_layers = [mp.PML(thickness = Lpml, direction = mp.Y)]

    # 파장, 주파수 설정
    wavelengths = np.linspace(0.40*um_scale, 0.70*um_scale, 31) 
    frequencies = 1/wavelengths
    nf = len(frequencies) # number of frequencies


    #source
    width = 0.4

    fcen_red = 1/(0.65*um_scale)
    fwidth_red = fcen_red * width

    fcen_green = 1/(0.55*um_scale)
    fwidth_green = fcen_green * width

    fcen_blue = 1/(0.45*um_scale)
    fwidth_blue = fcen_blue * width

    src_0 = mp.GaussianSource(frequency=fcen_red, fwidth=fwidth_red, is_integrated=True)

    src_1 = mp.GaussianSource(frequency=fcen_green, fwidth=fwidth_green, is_integrated=True)

    src_2 = mp.GaussianSource(frequency=fcen_blue, fwidth=fwidth_blue, is_integrated=True)

    source_center = mp.Vector3(0, Sy/ 2 - Lpml - Sourcespace / 2, 0) # Source 위치
    source_size = mp.Vector3(Sx, 0, 0)

    source = [mp.Source(src_0, component=mp.Ez, size=source_size, center=source_center,),
            mp.Source(src_1, component=mp.Ez, size=source_size, center=source_center,),
            mp.Source(src_2, component=mp.Ez, size=source_size, center=source_center,),]

    Nx = 64#int(round(design_region_resolution * design_region_width)) + 1
    Ny = 64#int(round(design_region_resolution * design_region_height)) + 1

    # 설계 영역과 물질을 바탕으로 설계 영역 설정
    design_variables = mp.MaterialGrid(mp.Vector3(Nx, Ny), SiO2, SiN, grid_type="U_MEAN")
    design_region = mpa.DesignRegion(
        design_variables,
        volume=mp.Volume(
            center=mp.Vector3(0, - Sy /2 + PDsize + design_region_height / 2, 0),
            size=mp.Vector3(design_region_width, design_region_height, 0),
        ),
    )

    """
        
    """
    # design region과 동일한 size의 Block 생성
    geometry = [
        mp.Block(
            center=design_region.center, size=design_region.size, material=design_variables
        ),
        mp.Block(
            center=mp.Vector3(0, -Sy/2 + PDsize/2, 0), size=mp.Vector3(Sx, PDsize, 0), material=SiO2
        ),
        # DTI가 있을 경우 사용
        mp.Block(
            center=mp.Vector3(-design_region_width/3, -Sy/2 + PDsize/2, 0), size=mp.Vector3(subpixelsize, PDsize, 0), material=SiPD
        ),
        mp.Block(
            center=mp.Vector3(0, -Sy/2 + PDsize/2, 0), size=mp.Vector3(subpixelsize, PDsize, 0), material=SiPD
        ),
        mp.Block(
            center=mp.Vector3(design_region_width/3, -Sy/2 + PDsize/2, 0), size=mp.Vector3(subpixelsize, PDsize, 0), material=SiPD
        )
    ]

    # Meep simulation 세팅
    sim = mp.Simulation(
        cell_size=cell_size, 
        boundary_layers=pml_layers,
        geometry=geometry,
        sources=source,
        default_material=Air, # 빈공간
        resolution=resolution,
        k_point = mp.Vector3(0,0,0) # bloch boundary
    )

    
    # 모니터 위치와 크기 설정 (focal point)
    #monitor_position_0, monitor_size_0 = mp.Vector3(-design_region_width/3, -Sy/2 + PDsize - 0.5/resolution), mp.Vector3(0.01,0) 
    #monitor_position_1, monitor_size_1 = mp.Vector3(0, -Sy/2 + PDsize - 0.5/resolution), mp.Vector3(0.01,0) 
    #monitor_position_2, monitor_size_2 = mp.Vector3(design_region_width/3, -Sy/2 + PDsize - 0.5/resolution), mp.Vector3(0.01,0)
    #monitor_position_3, monitor_size_3 = mp.Vector3(0, -Sy/2 + PDsize + design_region_height + 0.5/resolution), mp.Vector3(design_region_width,0)
    #모니터 위치와 크기 설정 (focal point)
    monitor_position_0, monitor_size_0 = mp.Vector3(-design_region_width/3, -Sy/2 + PDsize - 0.5/resolution), mp.Vector3(subpixelsize,0) 
    monitor_position_1, monitor_size_1 = mp.Vector3(0, -Sy/2 + PDsize - 0.5/resolution), mp.Vector3(subpixelsize,0) 
    monitor_position_2, monitor_size_2 = mp.Vector3(design_region_width/3, -Sy/2 + PDsize - 0.5/resolution), mp.Vector3(subpixelsize,0)



    # FourierFields를 통해 monitor_position에서 monitor_size만큼의 영역에 대한 Fourier transform을 구함
    FourierFields_0 = mpa.FourierFields(sim,mp.Volume(center=monitor_position_0,size=monitor_size_0),mp.Ez,yee_grid=True)

    FourierFields_1 = mpa.FourierFields(sim,mp.Volume(center=monitor_position_1,size=monitor_size_1),mp.Ez,yee_grid=True)

    FourierFields_2= mpa.FourierFields(sim,mp.Volume(center=monitor_position_2,size=monitor_size_2),mp.Ez,yee_grid=True)


    ob_list = [FourierFields_0, FourierFields_1, FourierFields_2,]
        
    
    def J_0(fields_0, fields_1, fields_2):
        red = npa.sum(npa.abs(fields_0[21:30,:]) **2)
        green = npa.sum(npa.abs(fields_1[11:20,:]) ** 2) 
        blue = npa.sum(npa.abs(fields_2[1:10,:]) ** 2) 

        if isinstance(red, np.floating):
            red_ = red
        else:
            red_ = red._value

        if isinstance(green, np.floating):
            green_ = green
        else:
            green_ = green._value

        if isinstance(blue, np.floating):
            blue_ = blue
        else:
            blue_ = blue._value

        red_list.append(red_)
        blue_list.append(blue_)
        green_list.append(green_)
        save_lists(red_list, blue_list, green_list)

        return blue + green + red
    

    # optimization 설정å
    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=[J_0],
        objective_arguments=ob_list,
        design_regions=[design_region],
        frequencies=frequencies,
        decay_by=1e-3, # 모니터에 남아있는 필드 값의 비율
    )

    #struct_random = np.random.choice([0, 1], size=(Nx*Ny))

    flattened_array = struct_np.flatten()
    
    # error handling
    #try:  
    opt.update_design([flattened_array])
    #opt.plot2D(True)
    #except:
    #   exit(1)
    
    


    #opt.plot2D(fields=mp.Ez)
    #plt.savefig('structure.png')
    fom, dJ_du = opt([flattened_array])
    g = np.sum(dJ_du, axis=1)
    #f0 = f0[0]  
    #print(f0)
    #print(dJ_du)

    return fom, g




def waveguide_sim(struct_np, t, exp_name, prop_dir='top',
                save_inter=False, interval=1, flag_last=False):
    import numpy as np
    import meep as mp
    import meep.adjoint as mpa
    import autograd.numpy as npa
    import os
    import matplotlib.pyplot as plt
    
    assert prop_dir in ['top', 'bottom', 'front']
    mp.verbosity(1)
    struct_np [struct_np > 1] = 1
    struct_np [struct_np < 0 ] = 0
    struct_np = np.squeeze(struct_np)
    # print(struct_np)

    #mp.verbosity(0)
    Si = mp.Medium(index=3.4)
    SiO2 = mp.Medium(index=1.44)

    resolution = 21

    Sx = 10
    Sy = 10
    cell_size = mp.Vector3(Sx, Sy)
    
    # pml_layers = [mp.PML(1.0)]
    pml_layers = [mp.PML(2.0)]
    
    fcen = 1 / 1.55
    width = 0.2
    fwidth = width * fcen    
    # source_center = [-3.1, 0, 0]
    # source_size = mp.Vector3(0, 1, 0)
    # source_center = [-3.2, 0, 0]
    source_center = [-2.7, 0, 0]
    source_size = mp.Vector3(0, 2, 0)
    kpoint = mp.Vector3(1, 0, 0)
    src = mp.GaussianSource(frequency=fcen, fwidth=fwidth)
    source = [
        mp.EigenModeSource(
            src,
            eig_band=1,
            direction=mp.NO_DIRECTION,
            eig_kpoint=kpoint,
            size=source_size,
            center=source_center,
        )
    ]

    design_region_resolution = 21
    Nx = 64#design_region_resolution +1
    Ny = 64#design_region_resolution +1

    design_variables = mp.MaterialGrid(mp.Vector3(Nx, Ny), SiO2, Si, grid_type="U_MEAN")
    design_region = mpa.DesignRegion(
        design_variables, volume=mp.Volume(center=mp.Vector3(), size=mp.Vector3(3, 3, 0))
    )

    """
        
    """
    if prop_dir == 'top':
        geometry = [
            mp.Block(
                center=mp.Vector3(x=-Sx / 4), material=Si, size=mp.Vector3(Sx / 2, 1, 0)
            ),  # horizontal waveguide: left (origin)
            mp.Block(
                center=mp.Vector3(y=Sy / 4), material=Si, size=mp.Vector3(1, Sy / 2, 0)
            ),  # vertical waveguide: top
            mp.Block(
                center=design_region.center, size=design_region.size, material=design_variables
            ),  # design region
            # The commented lines above impose symmetry by overlapping design region with the same design variable. However,
            # currently there is an issue of doing that; We give an alternative approach to impose symmetry in later tutorials.
            # See https://github.com/NanoComp/meep/issues/1984 and https://github.com/NanoComp/meep/issues/2093
        ]
        
    elif prop_dir == 'bottom':
        geometry = [
            mp.Block(
                center=mp.Vector3(x=-Sx / 4), material=Si, size=mp.Vector3(Sx / 2, 1, 0)
            ),  # horizontal waveguide: left (origin)
            mp.Block(
                center=mp.Vector3(y=-Sy / 4), material=Si, size=mp.Vector3(1, Sy / 2, 0)
            ),  # vertical waveguide: bottom
            mp.Block(
                center=design_region.center, size=design_region.size, material=design_variables
            ),  # design region
            # The commented lines above impose symmetry by overlapping design region with the same design variable. However,
            # currently there is an issue of doing that; We give an alternative approach to impose symmetry in later tutorials.
            # See https://github.com/NanoComp/meep/issues/1984 and https://github.com/NanoComp/meep/issues/2093
        ]
    elif prop_dir == 'front':
        geometry = [
            mp.Block(
                center=mp.Vector3(x=-Sx / 4), material=Si, size=mp.Vector3(Sx / 2, 1, 0)
            ),  # horizontal waveguide: left (origin)
            mp.Block(
                center=mp.Vector3(x=Sx / 4), material=Si, size=mp.Vector3(Sx / 2, 1, 0)
            ),  # horizontal waveguide: front
            mp.Block(
                center=design_region.center, size=design_region.size, material=design_variables
            ),  # design region
            # The commented lines above impose symmetry by overlapping design region with the same design variable. However,
            # currently there is an issue of doing that; We give an alternative approach to impose symmetry in later tutorials.
            # See https://github.com/NanoComp/meep/issues/1984 and https://github.com/NanoComp/meep/issues/2093
        ]

        
    

    sim = mp.Simulation(
        cell_size=cell_size,
        boundary_layers=pml_layers,
        geometry=geometry,
        sources=source,
        eps_averaging=True,
        subpixel_tol=1e-4,
        resolution=resolution,
    )

    
    TE_front = mpa.EigenmodeCoefficient(
        sim, mp.Volume(center=mp.Vector3(2.5, 0, 0), size=mp.Vector3(y=2)), mode=1
    )
    TE_top = mpa.EigenmodeCoefficient(
        sim, mp.Volume(center=mp.Vector3(0, 2.5, 0), size=mp.Vector3(x=2)), mode=1
    )
    TE_bottom = mpa.EigenmodeCoefficient(
        sim, mp.Volume(center=mp.Vector3(0, -2.5, 0), size=mp.Vector3(x=2)), mode=1, forward=False
    )
    TE_o = mpa.EigenmodeCoefficient(
        sim, mp.Volume(center=mp.Vector3(-2.5, 0, 0), size=mp.Vector3(y=2)), mode=1
    )
    
    ob_list = [TE_o]
    
    if prop_dir == 'top':
        ob_list.append(TE_top)
        # ob_list = [TE_o, TE_top]
    elif prop_dir == 'bottom':
        ob_list.append(TE_bottom)
        # ob_list = [TE_o, TE_bottom]
    elif prop_dir == 'front':
        ob_list.append(TE_front)
        # ob_list = [TE_o, TE_front]
    
    def J(source, target):
        return npa.abs(target / source) ** 2
    
    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=J,
        objective_arguments=ob_list,
        design_regions=[design_region],
        fcen=fcen,
        df=0,
        nf=1,
    )

    #struct_random = np.random.choice([0, 1], size=(Nx*Ny))

    flattened_array = struct_np.flatten()
    opt.update_design([flattened_array])
    #opt.plot2D(True)
    
    #if save_inter and (t % interval == 0):
    #    os.makedirs(f'figures/{exp_name}', exist_ok=True)
    #    plt.savefig(f'figures/{exp_name}/structure_t={t}.png')
            
    #if flag_last:
    #    os.makedirs(f'figures/{exp_name}', exist_ok=True)
    #    plt.savefig(f'figures/{exp_name}/structure_final.png')


    # if filename is not None:
    #     plt.savefig(f'structure_{filename}.png')
    # else:
    #     plt.savefig('sample/structure.png')
    #opt.plot2D(fields=mp.Ez)
    #plt.savefig('structure.png')

    fom, g = opt([flattened_array])
    fom = fom[0]
    #f0 = f0[0]  
    #print(f0)
    #print(dJ_du)
    return fom, g


def pbs_sim(struct_np, t, exp_name, prop_dir='top',
            save_inter=False, interval=1, flag_last=False, platform='soi',
            grad_blur_sigma_px=None, need_gradient=True):
    import numpy as np
    import meep as mp
    import meep.adjoint as mpa
    import autograd.numpy as npa

    mp.verbosity(1)
    struct_np = np.asarray(struct_np, dtype=float)
    struct_np = np.nan_to_num(struct_np, nan=0.5, posinf=1.0, neginf=0.0)
    struct_np = np.clip(struct_np, 0.0, 1.0)
    struct_np = np.squeeze(struct_np)

    cfg = get_pbs_platform_config(platform)
    transpose_model_image = bool(getattr(cfg, "model_image_transpose", False))
    if struct_np.ndim == 1:
        expected_size = cfg.grid_nx * cfg.grid_ny
        if struct_np.size != expected_size:
            raise ValueError(
                f"pbs_sim expected {expected_size} design values for platform '{platform}', "
                f"got {struct_np.size}."
            )
        model_shape = (
            (cfg.grid_ny, cfg.grid_nx)
            if transpose_model_image
            else (cfg.grid_nx, cfg.grid_ny)
        )
        struct_np = struct_np.reshape(model_shape)
    elif struct_np.ndim != 2:
        raise ValueError(
            f"pbs_sim expected a 2D structure grid after squeeze, got shape {struct_np.shape}."
        )
    if transpose_model_image:
        expected_model_shape = (cfg.grid_ny, cfg.grid_nx)
        if struct_np.shape != expected_model_shape:
            raise ValueError(
                f"pbs_sim expected model-image shape {expected_model_shape} for "
                f"transposed platform '{platform}', got {struct_np.shape}."
            )
        struct_np = struct_np.T

    bei_reference_plane = str(
        getattr(cfg, "bei_design_reference_plane", "midplane")
    ).strip().lower()
    if bei_reference_plane not in {"midplane", "top"}:
        raise ValueError(
            f"Unsupported design reference plane {bei_reference_plane!r}."
        )
    use_top_to_midplane = (
        cfg.simulation_dim == 2
        and bei_reference_plane == "top"
        and float(cfg.etch_depth_um) > 0.0
        and float(cfg.sidewall_angle_deg) > 0.0
    )
    simulation_struct = struct_np
    if use_top_to_midplane:
        from autograd import tensor_jacobian_product
        from .process_mapping import offset_density

        size_x = float(cfg.design_region_size_x_um or cfg.design_region_size_um)
        size_y = float(cfg.design_region_size_y_um or cfg.design_region_size_um)
        dx = size_x / cfg.grid_nx
        dy = size_y / cfg.grid_ny
        half_run_um = 0.5 * float(cfg.etch_depth_um) * np.tan(
            np.deg2rad(float(cfg.sidewall_angle_deg))
        )

        def _top_to_midplane(values):
            x = npa.reshape(values, (cfg.grid_nx, cfg.grid_ny))
            return offset_density(x, half_run_um, dx, dy)

        simulation_struct = np.asarray(_top_to_midplane(struct_np), dtype=float)

    objective_wavelengths_um, objective_weights = get_objective_wavelengths(cfg)

    def _safe_reset():
        try:
            mp.reset_meep()
        except Exception:
            pass

    allowed_props = {"top", "bottom", "front", "pbs"}
    if prop_dir not in allowed_props:
        raise ValueError(f"prop_dir must be one of {sorted(allowed_props)}")

    _env_cross_weight = os.environ.get("PBS_CROSS_WEIGHT", "").strip()
    cross_weight = float(_env_cross_weight) if _env_cross_weight else float(cfg.cross_weight)
    pbs_objective = os.environ.get("PBS_OBJECTIVE", "softmin").strip().lower()
    if pbs_objective not in {"softmin", "linear", "paper_minimax"}:
        raise ValueError(
            "PBS_OBJECTIVE must be 'softmin', 'linear', or 'paper_minimax', "
            f"got {pbs_objective!r}."
        )
    softmin_tau = float(os.environ.get("PBS_SOFTMIN_TAU", "0.05"))
    softmin_sum_weight = float(os.environ.get("PBS_SOFTMIN_SUM_WEIGHT", "0.1"))
    paper_target_error_scale = float(os.environ.get("PBS_PAPER_TARGET_ERROR_SCALE", "0.5"))
    paper_crosstalk_scale = float(os.environ.get("PBS_PAPER_CROSSTALK_SCALE", "0.15"))
    paper_tau = float(os.environ.get("PBS_PAPER_SMOOTHMAX_TAU", "0.10"))
    paper_sum_weight = float(os.environ.get("PBS_PAPER_SUM_WEIGHT", "0.25"))

    # Cap each forward/adjoint run so slowly-decaying slab modes (partial etch)
    # cannot make stop_when_dft_decayed run nearly forever. Read from
    # PBS_MAX_RUN_TIME env (plumbed by 01-sample.sh); default 200 meep units.
    _env_max_run_time = os.environ.get("PBS_MAX_RUN_TIME", "").strip()
    pbs_maximum_run_time = float(_env_max_run_time) if _env_max_run_time else float(cfg.default_max_run_time)
    _env_fwd_rt = os.environ.get("PBS_FORWARD_MAX_RUN_TIME", "").strip()
    pbs_forward_max_run_time = float(_env_fwd_rt) if _env_fwd_rt else pbs_maximum_run_time
    _env_decay = os.environ.get("PBS_DECAY_BY", "").strip()
    pbs_decay_by = float(_env_decay) if _env_decay else 1e-11
    band_wavelengths_um, band_frequencies = _parse_pbs_band_wavelengths(
        os.environ.get("PBS_BAND_WAVELENGTHS_UM", "")
    )
    if grad_blur_sigma_px is None:
        _env_blur = os.environ.get("PBS_GRAD_BLUR_SIGMA_PX", "").strip()
        blur_sigma = float(_env_blur) if _env_blur else 0.0
    else:
        blur_sigma = float(grad_blur_sigma_px)
    if blur_sigma < 0.0:
        raise ValueError(f"PBS_GRAD_BLUR_SIGMA_PX must be non-negative, got {blur_sigma}.")

    def _run_pol(pol):
        fom_acc = 0.0
        grad_acc = np.zeros_like(struct_np, dtype=float)
        desired_acc = 0.0
        cross_acc = 0.0
        center_desired = 0.0
        center_cross = 0.0

        if band_frequencies:
            _safe_reset()
            fcen = 0.5 * (band_frequencies[0] + band_frequencies[-1])
            fwidth = (
                max(0.25 * fcen, 2.5 * (band_frequencies[-1] - band_frequencies[0]))
                if len(band_frequencies) > 1
                else None
            )
            sim_data = build_pbs_simulation(
                mp,
                mpa,
                simulation_struct,
                pol,
                platform=cfg.name,
                fcen=fcen,
                fwidth=fwidth,
            )
            sim = sim_data["sim"]
            design_region = sim_data["design_region"]
            parity = sim_data["parity"]
            flattened_array = sim_data["flattened_weights"]
            port_source, port_top, port_bottom = build_pbs_ports(
                mp,
                mpa,
                sim,
                cfg,
                parity,
                pol,
                fcen,
            )

            if prop_dir == "top":
                ob_list = [port_source, port_top]

                def J(source_coef, top_coef):
                    denom = source_coef + 1e-12
                    return npa.mean(npa.abs(top_coef / denom) ** 2)

            elif prop_dir == "bottom":
                ob_list = [port_source, port_bottom]

                def J(source_coef, bottom_coef):
                    denom = source_coef + 1e-12
                    return npa.mean(npa.abs(bottom_coef / denom) ** 2)

            else:
                desired_port = port_top if pol == "TE" else port_bottom
                cross_port = port_bottom if pol == "TE" else port_top
                ob_list = [port_source, desired_port, cross_port]

                def J(source_coef, desired_coef, cross_coef):
                    denom = source_coef + 1e-12
                    desired = npa.abs(desired_coef / denom) ** 2
                    cross = npa.abs(cross_coef / denom) ** 2
                    if pbs_objective == "paper_minimax":
                        return _paper_minimax_channel_score(
                            npa,
                            desired,
                            cross,
                            paper_target_error_scale,
                            paper_crosstalk_scale,
                            paper_tau,
                        )
                    return npa.mean(desired - cross_weight * cross)

            opt = mpa.OptimizationProblem(
                simulation=sim,
                objective_functions=J,
                objective_arguments=ob_list,
                design_regions=[design_region],
                frequencies=list(band_frequencies),
                decay_by=pbs_decay_by,
                maximum_run_time=pbs_forward_max_run_time,
            )

            opt.forward_run()
            fom_acc = float(np.asarray(opt.f0).reshape(-1)[0])
            if need_gradient:
                opt.maximum_run_time = pbs_maximum_run_time
                _, g = opt(need_value=False, need_gradient=True)
                g_collapsed = _sum_wdm_frequency_gradients(g, len(band_frequencies))
                grad = project_design_gradient_to_structure(
                    g_collapsed, cfg, simulation_struct.shape, struct=simulation_struct
                )
                grad = np.asarray(grad, dtype=float).reshape(simulation_struct.shape)
                if use_top_to_midplane:
                    grad = np.asarray(
                        tensor_jacobian_product(_top_to_midplane, 0)(struct_np, grad),
                        dtype=float,
                    ).reshape(struct_np.shape)
                grad_acc = grad
            else:
                grad_acc = np.zeros_like(struct_np, dtype=float)
            if prop_dir not in ("top", "bottom"):
                try:
                    coeffs = opt.get_objective_arguments()
                    s = np.abs(np.asarray(coeffs[0]).reshape(-1))
                    d = np.abs(np.asarray(coeffs[1]).reshape(-1))
                    c = np.abs(np.asarray(coeffs[2]).reshape(-1))
                    denom = s + 1e-12
                    d_trans = (d / denom) ** 2
                    c_trans = (c / denom) ** 2
                    desired_acc = float(np.mean(d_trans))
                    cross_acc = float(np.mean(c_trans))
                    center_idx = len(band_frequencies) // 2
                    center_desired = float(d_trans[center_idx])
                    center_cross = float(c_trans[center_idx])
                except Exception:
                    pass
            return fom_acc, grad_acc, desired_acc, cross_acc, center_desired, center_cross

        for wavelength_um, weight in zip(objective_wavelengths_um, objective_weights):
            _safe_reset()
            fcen = 1 / wavelength_um
            sim_data = build_pbs_simulation(
                mp, mpa, simulation_struct, pol, platform=cfg.name, fcen=fcen
            )
            sim = sim_data["sim"]
            design_region = sim_data["design_region"]
            parity = sim_data["parity"]
            flattened_array = sim_data["flattened_weights"]
            port_source, port_top, port_bottom = build_pbs_ports(
                mp,
                mpa,
                sim,
                cfg,
                parity,
                pol,
                fcen,
            )

            if prop_dir == "top":
                ob_list = [port_source, port_top]

                def J(source_coef, top_coef):
                    denom = source_coef + 1e-12
                    return npa.abs(top_coef / denom) ** 2

            elif prop_dir == "bottom":
                ob_list = [port_source, port_bottom]

                def J(source_coef, bottom_coef):
                    denom = source_coef + 1e-12
                    return npa.abs(bottom_coef / denom) ** 2

            else:
                desired_port = port_top if pol == "TE" else port_bottom
                cross_port = port_bottom if pol == "TE" else port_top
                ob_list = [port_source, desired_port, cross_port]

                def J(source_coef, desired_coef, cross_coef):
                    denom = source_coef + 1e-12
                    desired = npa.abs(desired_coef / denom) ** 2
                    cross = npa.abs(cross_coef / denom) ** 2
                    if pbs_objective == "paper_minimax":
                        return _paper_minimax_channel_score(
                            npa,
                            desired,
                            cross,
                            paper_target_error_scale,
                            paper_crosstalk_scale,
                            paper_tau,
                        )
                    return desired - cross_weight * cross

            opt = mpa.OptimizationProblem(
                simulation=sim,
                objective_functions=J,
                objective_arguments=ob_list,
                design_regions=[design_region],
                fcen=fcen,
                df=0,
                nf=1,
                decay_by=pbs_decay_by,
                maximum_run_time=pbs_forward_max_run_time,
            )

            opt.forward_run()
            fom_acc += weight * float(np.asarray(opt.f0).reshape(-1)[0])
            if need_gradient:
                opt.maximum_run_time = pbs_maximum_run_time
                _, g = opt(need_value=False, need_gradient=True)
                grad = project_design_gradient_to_structure(
                    g, cfg, simulation_struct.shape, struct=simulation_struct
                )
                grad = np.asarray(grad, dtype=float).reshape(simulation_struct.shape)
                if use_top_to_midplane:
                    grad = np.asarray(
                        tensor_jacobian_product(_top_to_midplane, 0)(struct_np, grad),
                        dtype=float,
                    ).reshape(struct_np.shape)
                grad_acc += weight * grad
            # Capture desired/cross transmission for monitoring (pbs branch only).
            if prop_dir not in ("top", "bottom"):
                try:
                    coeffs = opt.get_objective_arguments()
                    s = float(np.abs(np.asarray(coeffs[0]).flatten()[0]))
                    d = float(np.abs(np.asarray(coeffs[1]).flatten()[0]))
                    c = float(np.abs(np.asarray(coeffs[2]).flatten()[0]))
                    denom = s + 1e-12
                    desired_acc += weight * (d / denom) ** 2
                    cross_acc += weight * (c / denom) ** 2
                except Exception:
                    pass
        center_desired = desired_acc
        center_cross = cross_acc
        return fom_acc, grad_acc, desired_acc, cross_acc, center_desired, center_cross

    _safe_reset()
    fom_te, g_te, te_desired, te_cross, te_center_desired, te_center_cross = _run_pol("TE")
    _safe_reset()
    fom_tm, g_tm, tm_desired, tm_cross, tm_center_desired, tm_center_cross = _run_pol("TM")

    # Optional TE weighting (PBS_TE_WEIGHT env, default 1.0 = equal weight).
    te_weight = float(os.environ.get("PBS_TE_WEIGHT", "1.0"))
    weighted_fom_te = te_weight * fom_te
    if pbs_objective == "paper_minimax" and prop_dir not in ("top", "bottom"):
        fom, branch_te_weight, branch_tm_weight = _softmin_two(
            weighted_fom_te, fom_tm, paper_tau, sum_weight=paper_sum_weight
        )
        g = (branch_te_weight * te_weight) * g_te + branch_tm_weight * g_tm
    elif pbs_objective == "softmin" and prop_dir not in ("top", "bottom"):
        fom, branch_te_weight, branch_tm_weight = _softmin_two(
            weighted_fom_te, fom_tm, softmin_tau, sum_weight=softmin_sum_weight
        )
        g = (branch_te_weight * te_weight) * g_te + branch_tm_weight * g_tm
    else:
        branch_te_weight = te_weight
        branch_tm_weight = 1.0
        fom = weighted_fom_te + fom_tm
        g = te_weight * g_te + g_tm

    if blur_sigma > 0.0:
        from scipy.ndimage import gaussian_filter

        g = gaussian_filter(np.asarray(g, dtype=float), sigma=blur_sigma, mode="nearest")
        fixed_mask = get_fixed_port_mask(cfg)
        if fixed_mask.any() and fixed_mask.shape == g.shape:
            g = np.array(g, copy=True)
            g[fixed_mask] = 0.0

    worst_margin = pbs_worst_margin(
        te_weight * (te_desired - cross_weight * te_cross),
        tm_desired - cross_weight * tm_cross,
    )
    if prop_dir not in ("top", "bottom"):
        if pbs_objective == "paper_minimax":
            selection_fom = float(fom)
            selection_metric = "pbs_paper_normalized_minimax_v1"
        else:
            selection_fom = pbs_worst_margin(weighted_fom_te, fom_tm)
            selection_metric = PBS_SELECTION_METRIC
    else:
        selection_fom = float(fom)
        selection_metric = ""

    # Expose per-pol breakdown so the sampling loop can log it every step.
    LAST_PBS_METRICS.clear()
    LAST_PBS_METRICS.update({
        "fom_te": float(fom_te),
        "fom_tm": float(fom_tm),
        "te_desired": float(te_desired),
        "te_cross": float(te_cross),
        "tm_desired": float(tm_desired),
        "tm_cross": float(tm_cross),
        "te_center_desired": float(te_center_desired),
        "te_center_cross": float(te_center_cross),
        "tm_center_desired": float(tm_center_desired),
        "tm_center_cross": float(tm_center_cross),
        "pbs_band_wavelengths_um": ",".join(f"{w:g}" for w in band_wavelengths_um),
        "pbs_grad_blur_sigma_px": float(blur_sigma),
        "pbs_objective": pbs_objective,
        "pbs_cross_weight": float(cross_weight),
        "pbs_paper_target_error_scale": (
            float(paper_target_error_scale) if pbs_objective == "paper_minimax" else ""
        ),
        "pbs_paper_crosstalk_scale": (
            float(paper_crosstalk_scale) if pbs_objective == "paper_minimax" else ""
        ),
        "pbs_paper_smoothmax_tau": (
            float(paper_tau) if pbs_objective == "paper_minimax" else ""
        ),
        "pbs_paper_sum_weight": (
            float(paper_sum_weight) if pbs_objective == "paper_minimax" else ""
        ),
        "softmin_tau": float(softmin_tau) if pbs_objective == "softmin" else "",
        "softmin_sum_weight": float(softmin_sum_weight) if pbs_objective == "softmin" else "",
        "softmin_te_branch_weight": float(branch_te_weight),
        "softmin_tm_branch_weight": float(branch_tm_weight),
        "worst_margin_fom": float(worst_margin),
        "selection_fom": float(selection_fom),
        "selection_metric": selection_metric,
    })

    if transpose_model_image:
        g = np.ascontiguousarray(np.asarray(g).T)
    return fom, g


def splitter_sim(struct_np, t, exp_name, prop_dir='split',
                 save_inter=False, interval=1, flag_last=False,
                 platform='soi', pol='TE'):
    import numpy as np
    import meep as mp
    import meep.adjoint as mpa
    import autograd.numpy as npa

    mp.verbosity(1)
    struct_np = np.asarray(struct_np, dtype=float)
    struct_np = np.nan_to_num(struct_np, nan=0.5, posinf=1.0, neginf=0.0)
    struct_np = np.clip(struct_np, 0.0, 1.0)
    struct_np = np.squeeze(struct_np)

    cfg = get_pbs_platform_config(platform)
    if struct_np.ndim == 1:
        expected_size = cfg.grid_nx * cfg.grid_ny
        if struct_np.size != expected_size:
            raise ValueError(
                f"splitter_sim expected {expected_size} design values for platform '{platform}', "
                f"got {struct_np.size}."
            )
        struct_np = struct_np.reshape(cfg.grid_nx, cfg.grid_ny)
    elif struct_np.ndim != 2:
        raise ValueError(
            f"splitter_sim expected a 2D structure grid after squeeze, got shape {struct_np.shape}."
        )

    pol = (pol or "TE").upper()
    if pol not in ("TE", "TM"):
        raise ValueError("splitter_sim pol must be 'TE' or 'TM'.")

    if prop_dir not in {"split", "top", "bottom"}:
        raise ValueError("splitter_sim prop_dir must be one of ['split', 'top', 'bottom'].")

    objective_wavelengths_um, objective_weights = get_objective_wavelengths(cfg)

    def _safe_reset():
        try:
            mp.reset_meep()
        except Exception:
            pass

    _env_max_run_time = os.environ.get("PBS_MAX_RUN_TIME", "").strip()
    maximum_run_time = float(_env_max_run_time) if _env_max_run_time else 200.0

    fom_acc = 0.0
    grad_acc = np.zeros_like(struct_np, dtype=float)
    top_acc = 0.0
    bottom_acc = 0.0

    for wavelength_um, weight in zip(objective_wavelengths_um, objective_weights):
        _safe_reset()
        fcen = 1 / wavelength_um
        sim_data = build_pbs_simulation(mp, mpa, struct_np, pol, platform=cfg.name, fcen=fcen)
        sim = sim_data["sim"]
        design_region = sim_data["design_region"]
        parity = sim_data["parity"]
        flattened_array = sim_data["flattened_weights"]
        port_source, port_top, port_bottom = build_pbs_ports(
            mp, mpa, sim, cfg, parity, pol, fcen
        )
        if prop_dir == "top":
            ob_list = [port_source, port_top]

            def J(source_coef, top_coef):
                denom = source_coef + 1e-12
                return npa.abs(top_coef / denom) ** 2

        elif prop_dir == "bottom":
            ob_list = [port_source, port_bottom]

            def J(source_coef, bottom_coef):
                denom = source_coef + 1e-12
                return npa.abs(bottom_coef / denom) ** 2

        else:
            ob_list = [port_source, port_top, port_bottom]

            def J(source_coef, top_coef, bottom_coef):
                denom = source_coef + 1e-12
                top = npa.abs(top_coef / denom) ** 2
                bottom = npa.abs(bottom_coef / denom) ** 2
                return 4.0 * top * bottom / (top + bottom + 1e-12)

        opt = mpa.OptimizationProblem(
            simulation=sim,
            objective_functions=J,
            objective_arguments=ob_list,
            design_regions=[design_region],
            fcen=fcen,
            df=0,
            nf=1,
            maximum_run_time=maximum_run_time,
        )

        opt.update_design([flattened_array])
        fom, g = opt([flattened_array])
        grad = project_design_gradient_to_structure(
            g, cfg, struct_np.shape, struct=struct_np
        )
        grad = np.asarray(grad, dtype=float).reshape(struct_np.shape)
        fom_acc += weight * float(fom[0])
        grad_acc += weight * grad

        try:
            coeffs = opt.get_objective_arguments()
            s = float(np.abs(np.asarray(coeffs[0]).flatten()[0]))
            denom = s + 1e-12
            if prop_dir == "top":
                top_acc += weight * (float(np.abs(np.asarray(coeffs[1]).flatten()[0])) / denom) ** 2
            elif prop_dir == "bottom":
                bottom_acc += weight * (float(np.abs(np.asarray(coeffs[1]).flatten()[0])) / denom) ** 2
            else:
                top_acc += weight * (float(np.abs(np.asarray(coeffs[1]).flatten()[0])) / denom) ** 2
                bottom_acc += weight * (float(np.abs(np.asarray(coeffs[2]).flatten()[0])) / denom) ** 2
        except Exception:
            pass

    LAST_PBS_METRICS.clear()
    LAST_PBS_METRICS.update({
        "fom_te": float(fom_acc) if pol == "TE" else "",
        "fom_tm": float(fom_acc) if pol == "TM" else "",
        "te_desired": float(top_acc) if pol == "TE" else "",
        "te_cross": float(bottom_acc) if pol == "TE" else "",
        "tm_desired": float(top_acc) if pol == "TM" else "",
        "tm_cross": float(bottom_acc) if pol == "TM" else "",
    })

    return fom_acc, grad_acc


def wdm_sim(struct_np, t, exp_name, prop_dir='wdm',
            save_inter=False, interval=1, flag_last=False,
            platform='tfln_70'):
    """Two-channel WDM objective on an otherwise unchanged PBS platform.

    By default the shorter wavelength is routed to the upper port and the
    longer wavelength to the lower port. Geometry, materials, ports and process
    mapping all come directly from ``platform``; only the objective differs
    from PBS. The fixed objective used by the production WDM launcher is

      w_s (a T_short,top - b T_short,bottom - r R_short - h H_short)
      + w_l (a T_long,bottom - b T_long,top - r R_long - h H_long).

    This is a fixed port-overlap target: reward the desired TE00 output and
    suppress the wrong TE00 output at each wavelength. Reflection and
    higher-order-mode terms are optional fixed guardrails. A legacy linear
    alias and branch-balanced soft-min remain available for older launchers.
    """
    import meep as mp
    import meep.adjoint as mpa
    import autograd.numpy as npa

    mp.verbosity(1)
    struct_np = np.asarray(struct_np, dtype=float)
    struct_np = np.nan_to_num(struct_np, nan=0.5, posinf=1.0, neginf=0.0)
    struct_np = np.clip(np.squeeze(struct_np), 0.0, 1.0)

    cfg = get_pbs_platform_config(platform)
    transpose_model_image = bool(getattr(cfg, "model_image_transpose", False))
    if struct_np.ndim == 1:
        expected_size = cfg.grid_nx * cfg.grid_ny
        if struct_np.size != expected_size:
            raise ValueError(
                f"wdm_sim expected {expected_size} design values for platform "
                f"'{platform}', got {struct_np.size}."
            )
        model_shape = (
            (cfg.grid_ny, cfg.grid_nx)
            if transpose_model_image
            else (cfg.grid_nx, cfg.grid_ny)
        )
        struct_np = struct_np.reshape(model_shape)
    elif struct_np.ndim != 2:
        raise ValueError(
            f"wdm_sim expected a 2D structure grid after squeeze, got {struct_np.shape}."
        )
    if transpose_model_image:
        expected_model_shape = (cfg.grid_ny, cfg.grid_nx)
        if struct_np.shape != expected_model_shape:
            raise ValueError(
                f"wdm_sim expected model-image shape {expected_model_shape} for "
                f"transposed platform '{platform}', got {struct_np.shape}."
            )
        struct_np = struct_np.T

    bei_reference_plane = str(
        getattr(cfg, "bei_design_reference_plane", "midplane")
    ).strip().lower()
    if bei_reference_plane not in {"midplane", "top"}:
        raise ValueError(
            f"Unsupported BEI design reference plane {bei_reference_plane!r}."
        )
    top_to_midplane_alpha = 0.0
    simulation_struct = struct_np
    if bei_reference_plane == "top":
        from autograd import tensor_jacobian_product

        size_x = float(cfg.design_region_size_x_um or cfg.design_region_size_um)
        size_y = float(cfg.design_region_size_y_um or cfg.design_region_size_um)
        dx = size_x / cfg.grid_nx
        dy = size_y / cfg.grid_ny
        half_run_um = 0.5 * float(cfg.etch_depth_um) * np.tan(
            np.deg2rad(float(cfg.sidewall_angle_deg))
        )
        top_to_midplane_alpha_x = float(np.clip(half_run_um / dx, 0.0, 1.0))
        top_to_midplane_alpha_y = float(np.clip(half_run_um / dy, 0.0, 1.0))
        top_to_midplane_alpha = max(
            top_to_midplane_alpha_x, top_to_midplane_alpha_y
        )

        def _top_to_midplane(values, alpha_x, alpha_y):
            """Use the same physical cross-section map as 3D reconstruction."""
            from .process_mapping import offset_density
            x = npa.reshape(values, (cfg.grid_nx, cfg.grid_ny))
            return offset_density(x, half_run_um, dx, dy)

        simulation_struct = np.asarray(
            _top_to_midplane(
                struct_np, top_to_midplane_alpha_x, top_to_midplane_alpha_y
            ), dtype=float
        )

    configured_wavelengths, _ = get_objective_wavelengths(cfg)
    default_short = min(configured_wavelengths) if len(configured_wavelengths) >= 2 else 1.31
    default_long = max(configured_wavelengths) if len(configured_wavelengths) >= 2 else 1.55
    short_wavelength = float(
        os.environ.get("WDM_SHORT_WAVELENGTH_UM", str(default_short))
    )
    long_wavelength = float(
        os.environ.get("WDM_LONG_WAVELENGTH_UM", str(default_long))
    )
    if short_wavelength <= 0.0 or long_wavelength <= 0.0:
        raise ValueError("WDM wavelengths must be positive.")
    if short_wavelength >= long_wavelength:
        raise ValueError(
            "WDM_SHORT_WAVELENGTH_UM must be smaller than "
            "WDM_LONG_WAVELENGTH_UM."
        )

    short_output_port = os.environ.get(
        "WDM_SHORT_OUTPUT_PORT", cfg.wdm_short_output_port
    ).strip().lower()
    if short_output_port not in {"top", "bottom"}:
        raise ValueError("WDM_SHORT_OUTPUT_PORT must be 'top' or 'bottom'.")
    long_output_port = "bottom" if short_output_port == "top" else "top"

    pol = os.environ.get("WDM_POL", "TE").strip().upper()
    if pol not in {"TE", "TM"}:
        raise ValueError("WDM_POL must be 'TE' or 'TM'.")
    final_cross_weight = float(os.environ.get("WDM_CROSS_WEIGHT", "1.0"))
    desired_weight = float(os.environ.get("WDM_DESIRED_WEIGHT", "2.0"))
    final_reflect_weight = float(os.environ.get("WDM_REFLECT_WEIGHT", "0.2"))
    short_weight = float(os.environ.get("WDM_SHORT_WEIGHT", "1.0"))
    long_weight = float(os.environ.get("WDM_LONG_WEIGHT", "1.0"))
    objective_mode = os.environ.get("WDM_OBJECTIVE", "linear").strip().lower()
    if objective_mode not in {"fixed", "linear", "softmin", "paper_minimax"}:
        raise ValueError(
            "WDM_OBJECTIVE must be 'fixed', 'linear', 'softmin', or "
            "'paper_minimax'."
        )
    tau = float(os.environ.get("WDM_SOFTMIN_TAU", "0.1"))
    sum_weight = float(os.environ.get("WDM_SOFTMIN_SUM_WEIGHT", "0.2"))
    paper_band_samples = int(os.environ.get("WDM_PAPER_BAND_SAMPLES", "5"))
    paper_target_error_scale = float(
        os.environ.get("WDM_PAPER_TARGET_ERROR_SCALE", "0.5")
    )
    paper_crosstalk_scale = float(
        os.environ.get("WDM_PAPER_CROSSTALK_SCALE", "0.1")
    )
    paper_tau = float(os.environ.get("WDM_PAPER_SMOOTHMAX_TAU", "0.1"))
    short_band_min = float(
        os.environ.get("WDM_SHORT_BAND_MIN_UM", str(short_wavelength))
    )
    short_band_max = float(
        os.environ.get("WDM_SHORT_BAND_MAX_UM", str(short_wavelength))
    )
    long_band_min = float(
        os.environ.get("WDM_LONG_BAND_MIN_UM", str(long_wavelength))
    )
    long_band_max = float(
        os.environ.get("WDM_LONG_BAND_MAX_UM", str(long_wavelength))
    )
    if objective_mode == "paper_minimax":
        if paper_band_samples < 1:
            raise ValueError("WDM_PAPER_BAND_SAMPLES must be at least 1.")
        if not (0.0 < short_band_min <= short_wavelength <= short_band_max):
            raise ValueError("The short center wavelength must lie inside its band.")
        if not (0.0 < long_band_min <= long_wavelength <= long_band_max):
            raise ValueError("The long center wavelength must lie inside its band.")
        if short_band_max >= long_band_min:
            raise ValueError("The short and long WDM bands must not overlap.")
        # Validate these once before constructing the expensive simulations.
        _paper_minimax_channel_score(
            np,
            np.asarray([1.0]),
            np.asarray([0.0]),
            paper_target_error_scale,
            paper_crosstalk_scale,
            paper_tau,
        )
    final_throughput_weight = float(
        os.environ.get("WDM_THROUGHPUT_WEIGHT", "0.0")
    )
    final_higher_mode_weight = float(
        os.environ.get("WDM_HIGHER_MODE_WEIGHT", "0.0")
    )
    higher_mode_count = int(os.environ.get("WDM_HIGHER_MODE_COUNT", "1"))
    higher_mode_span_y = float(
        os.environ.get("WDM_HIGHER_MODE_SPAN_Y_UM", "2.2")
    )
    reflection_mode_count = int(
        os.environ.get("WDM_REFLECTION_MODE_COUNT", "1")
    )
    reflection_mode_span_y = float(
        os.environ.get("WDM_REFLECTION_MODE_SPAN_Y_UM", "2.4")
    )
    if (final_cross_weight < 0.0 or desired_weight <= 0.0
            or final_reflect_weight < 0.0
            or short_weight <= 0.0 or long_weight <= 0.0
            or final_throughput_weight < 0.0
            or final_higher_mode_weight < 0.0):
        raise ValueError(
            "WDM desired/channel weights must be positive and cross/reflection "
            "weights non-negative; WDM throughput/higher-mode weights must be "
            "non-negative."
        )
    if higher_mode_count < 1:
        raise ValueError("WDM_HIGHER_MODE_COUNT must be at least 1.")
    if higher_mode_span_y <= 0.0:
        raise ValueError("WDM_HIGHER_MODE_SPAN_Y_UM must be positive.")
    if reflection_mode_count < 1:
        raise ValueError("WDM_REFLECTION_MODE_COUNT must be at least 1.")
    if reflection_mode_span_y <= 0.0:
        raise ValueError("WDM_REFLECTION_MODE_SPAN_Y_UM must be positive.")

    total_steps = int(os.environ.get("WDM_TOTAL_STEPS", "100"))
    current_step = max(1, min(total_steps, total_steps - int(t)))
    curriculum_enabled = (
        os.environ.get("WDM_CURRICULUM", "False").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    gradient_balance = os.environ.get("WDM_GRADIENT_BALANCE", "sum").strip().lower()
    _validate_fixed_wdm_configuration(
        objective_mode, curriculum_enabled, gradient_balance
    )
    if curriculum_enabled:
        curriculum = _wdm_curriculum_weights(
            step=current_step,
            warmup_step=int(os.environ.get("WDM_CURRICULUM_WARMUP_STEP", "30")),
            strict_step=int(os.environ.get("WDM_CURRICULUM_STRICT_STEP", "70")),
            final_cross=final_cross_weight,
            final_reflect=final_reflect_weight,
            final_higher_mode=final_higher_mode_weight,
            final_throughput=final_throughput_weight,
            start_cross=float(
                os.environ.get("WDM_CURRICULUM_START_CROSS_WEIGHT", "0.0")
            ),
            start_reflect=float(
                os.environ.get("WDM_CURRICULUM_START_REFLECT_WEIGHT", "0.0")
            ),
            start_higher_mode=float(
                os.environ.get("WDM_CURRICULUM_START_HIGHER_MODE_WEIGHT", "0.0")
            ),
            start_throughput=float(
                os.environ.get("WDM_CURRICULUM_START_THROUGHPUT_WEIGHT", "1.0")
            ),
        )
    else:
        curriculum = {
            "stage": "fixed" if objective_mode == "fixed" else "strict",
            "progress": 1.0,
            "cross_weight": final_cross_weight,
            "reflect_weight": final_reflect_weight,
            "higher_mode_weight": final_higher_mode_weight,
            "throughput_weight": final_throughput_weight,
        }
    cross_weight = curriculum["cross_weight"]
    reflect_weight = curriculum["reflect_weight"]
    higher_mode_weight = curriculum["higher_mode_weight"]
    throughput_weight = curriculum["throughput_weight"]
    maximum_run_time = float(
        os.environ.get("PBS_MAX_RUN_TIME", "").strip() or 200.0
    )

    def _release_simulation(sim):
        """Release Meep's C++ storage after each completed WDM channel."""
        try:
            sim.reset_meep()
        except Exception as exc:
            raise RuntimeError(
                "Failed to release Meep simulation state after a WDM channel"
            ) from exc

    def _make_channel_problem(wavelength_um, desired_port, wavelengths_um):
        fcen = 1.0 / wavelength_um
        sim_data = build_pbs_simulation(
            mp, mpa, simulation_struct, pol, platform=cfg.name, fcen=fcen
        )
        sim = sim_data["sim"]
        design_region = sim_data["design_region"]
        parity = sim_data["parity"]
        flattened_array = sim_data["flattened_weights"]
        port_source, port_top, port_bottom = build_pbs_ports(
            mp, mpa, sim, cfg, parity, pol, fcen
        )
        layout = get_transverse_port_layout(cfg)
        source_volume = get_monitor_volume(
            mp,
            cfg,
            cfg.monitor_x_in,
            layout["input_center_y"],
            layout["input_monitor_span_y"],
        )
        source_band = select_pol_band(
            mp, sim, cfg, fcen, source_volume, pol, parity
        )
        if reflection_mode_count == 1:
            reflection_coefficients = [
                mpa.EigenmodeCoefficient(
                    sim,
                    source_volume,
                    mode=source_band,
                    forward=False,
                    eig_parity=parity,
                )
            ]
            reflection_bands = [source_band]
        else:
            (
                reflection_coefficients,
                reflection_bands,
            ) = build_pbs_input_reflection_ports(
                mp,
                mpa,
                sim,
                cfg,
                max_mode=reflection_mode_count,
                monitor_span_y=reflection_mode_span_y,
            )
        if desired_port == "top":
            desired, cross = port_top, port_bottom
        else:
            desired, cross = port_bottom, port_top

        top_higher = []
        bottom_higher = []
        top_higher_bands = []
        bottom_higher_bands = []
        # Keep measuring the final strict-mode penalty during curriculum warmup
        # even when its effective training weight is temporarily zero. Otherwise
        # best-structure scores from early and late stages would not be comparable.
        if final_higher_mode_weight > 0.0 and higher_mode_count > 1:
            (
                top_higher,
                bottom_higher,
                top_higher_bands,
                bottom_higher_bands,
            ) = build_pbs_output_mode_mismatch_ports(
                mp,
                mpa,
                sim,
                cfg,
                parity,
                pol,
                fcen,
                max_mode=higher_mode_count,
                monitor_span_y=higher_mode_span_y,
            )
        higher_mode_coefficients = top_higher + bottom_higher

        # Fill these coefficients only after both wavelength forward runs are
        # available. Retaining both forward states lets each wavelength use one
        # exact combined adjoint for margin plus throughput.
        controls = {"margin": 1.0, "throughput": 0.0}

        def J(
            source_coef,
            desired_coef,
            cross_coef,
            *modal_coeffs,
        ):
            reflect_coeffs = modal_coeffs[: len(reflection_coefficients)]
            higher_mode_coeffs = modal_coeffs[len(reflection_coefficients):]
            desired_trans, cross_trans, _, _, margin = _wdm_channel_terms(
                npa,
                source_coef,
                desired_coef,
                cross_coef,
                reflect_coeffs,
                higher_mode_coeffs,
                desired_weight,
                cross_weight,
                reflect_weight,
                higher_mode_weight,
            )
            if objective_mode == "paper_minimax":
                channel_score = _paper_minimax_channel_score(
                    npa,
                    desired_trans,
                    cross_trans,
                    paper_target_error_scale,
                    paper_crosstalk_scale,
                    paper_tau,
                )
                return controls["margin"] * channel_score
            return controls["margin"] * margin + controls["throughput"] * desired_trans

        frequencies = [1.0 / float(value) for value in wavelengths_um]

        opt = mpa.OptimizationProblem(
            simulation=sim,
            objective_functions=J,
            objective_arguments=[
                port_source,
                desired,
                cross,
                *reflection_coefficients,
                *higher_mode_coefficients,
            ],
            design_regions=[design_region],
            frequencies=frequencies,
            maximum_run_time=maximum_run_time,
        )
        opt.update_design([flattened_array])
        return {
            "sim": sim,
            "opt": opt,
            "controls": controls,
            "flattened_array": flattened_array,
            "wavelengths_um": tuple(float(value) for value in wavelengths_um),
            "reflection_argument_count": len(reflection_coefficients),
            "reflection_bands": tuple(reflection_bands),
            "higher_mode_argument_count": len(higher_mode_coefficients),
            "top_higher_mode_bands": tuple(top_higher_bands),
            "bottom_higher_mode_bands": tuple(bottom_higher_bands),
            "released": False,
        }

    def _forward_channel(context):
        opt = context["opt"]
        opt([context["flattened_array"]], need_gradient=False)
        coeffs = opt.get_objective_arguments()
        expected_count = (
            3
            + int(context["reflection_argument_count"])
            + int(context["higher_mode_argument_count"])
        )
        if len(coeffs) != expected_count:
            raise RuntimeError(
                "WDM objective returned an unexpected coefficient count: "
                f"expected {expected_count}, got {len(coeffs)}."
            )

        amplitude_arrays = []
        for index, coefficient in enumerate(coeffs):
            values = np.asarray(coefficient).reshape(-1)
            if values.size != len(context["wavelengths_um"]):
                raise RuntimeError(f"WDM coefficient {index} is empty.")
            amplitudes = np.abs(values)
            if not np.all(np.isfinite(amplitudes)):
                raise RuntimeError(
                    f"WDM coefficient {index} contains non-finite values."
                )
            amplitude_arrays.append(amplitudes)
        source_amp = amplitude_arrays[0]
        if np.any(source_amp <= 1e-12):
            raise RuntimeError(
                "WDM source-mode amplitude is zero; normalized port powers are invalid."
            )
        desired_trans = (amplitude_arrays[1] / source_amp) ** 2
        cross_trans = (amplitude_arrays[2] / source_amp) ** 2
        reflection_start = 3
        reflection_end = reflection_start + int(
            context["reflection_argument_count"]
        )
        reflection = np.zeros_like(desired_trans) + sum(
            (amplitude / source_amp) ** 2
            for amplitude in amplitude_arrays[reflection_start:reflection_end]
        )
        higher_mode_trans = np.zeros_like(desired_trans) + sum(
            (amplitude / source_amp) ** 2
            for amplitude in amplitude_arrays[reflection_end:]
        )
        margin = (
            desired_weight * desired_trans
            - cross_weight * cross_trans
            - reflect_weight * reflection
            - higher_mode_weight * higher_mode_trans
        )
        center_index = int(np.argmin(np.abs(
            np.asarray(context["wavelengths_um"]) - np.mean(context["wavelengths_um"])
        )))
        if objective_mode == "paper_minimax":
            channel_score = _paper_minimax_channel_score(
                np,
                desired_trans,
                cross_trans,
                paper_target_error_scale,
                paper_crosstalk_scale,
                paper_tau,
            )
            margin_value = float(channel_score)
        else:
            margin_value = float(np.asarray(margin).reshape(-1)[center_index])
        context.update({
            "margin": margin_value,
            "desired": float(desired_trans[center_index]),
            "cross": float(cross_trans[center_index]),
            "reflection": float(np.asarray(reflection).reshape(-1)[center_index]),
            "higher_mode": float(np.asarray(higher_mode_trans).reshape(-1)[center_index]),
            "desired_band": tuple(float(value) for value in desired_trans),
            "cross_band": tuple(float(value) for value in cross_trans),
        })

    def _release_context(context):
        if context is not None and not context.get("released", False):
            _release_simulation(context["sim"])
            context["released"] = True

    def _adjoint_channel(context, margin_multiplier, throughput_multiplier):
        context["controls"]["margin"] = float(margin_multiplier)
        context["controls"]["throughput"] = float(throughput_multiplier)
        _, channel_grad = context["opt"](
            need_value=False,
            need_gradient=True,
        )
        channel_grad = _sum_wdm_frequency_gradients(
            channel_grad, len(context["wavelengths_um"])
        )
        grad = project_design_gradient_to_structure(
            channel_grad, cfg, simulation_struct.shape, struct=simulation_struct
        )
        grad = np.asarray(grad, dtype=float).reshape(simulation_struct.shape)
        if bei_reference_plane == "top":
            grad = np.asarray(
                tensor_jacobian_product(_top_to_midplane, 0)(
                    struct_np,
                    top_to_midplane_alpha_x,
                    top_to_midplane_alpha_y,
                    grad,
                ),
                dtype=float,
            ).reshape(struct_np.shape)
        _release_context(context)
        return grad

    short_context = None
    long_context = None
    try:
        if objective_mode == "paper_minimax":
            short_wavelengths = np.linspace(
                short_band_min, short_band_max, paper_band_samples
            )
            long_wavelengths = np.linspace(
                long_band_min, long_band_max, paper_band_samples
            )
        else:
            short_wavelengths = np.asarray([short_wavelength])
            long_wavelengths = np.asarray([long_wavelength])
        short_context = _make_channel_problem(
            short_wavelength, short_output_port, short_wavelengths
        )
        _forward_channel(short_context)
        long_context = _make_channel_problem(
            long_wavelength, long_output_port, long_wavelengths
        )
        _forward_channel(long_context)

        short_fom = short_context["margin"]
        long_fom = long_context["margin"]
        short_desired = short_context["desired"]
        short_cross = short_context["cross"]
        short_reflection = short_context["reflection"]
        short_higher_mode = short_context["higher_mode"]
        long_desired = long_context["desired"]
        long_cross = long_context["cross"]
        long_reflection = long_context["reflection"]
        long_higher_mode = long_context["higher_mode"]

        weighted_short = short_weight * short_fom
        weighted_long = long_weight * long_fom
        if objective_mode == "paper_minimax":
            margin_fom, branch_short_weight, branch_long_weight = _softmin_two(
                weighted_short, weighted_long, paper_tau, 0.0
            )
        elif objective_mode == "softmin":
            margin_fom, branch_short_weight, branch_long_weight = _softmin_two(
                weighted_short, weighted_long, tau, sum_weight
            )
        else:
            margin_fom = weighted_short + weighted_long
            branch_short_weight = 1.0
            branch_long_weight = 1.0

        throughput_bonus = 0.0 if objective_mode == "paper_minimax" else throughput_weight * (
            short_weight * short_desired + long_weight * long_desired
        )
        fom = margin_fom + throughput_bonus

        short_grad = _adjoint_channel(
            short_context,
            branch_short_weight * short_weight,
            throughput_weight * short_weight,
        )
        long_grad = _adjoint_channel(
            long_context,
            branch_long_weight * long_weight,
            throughput_weight * long_weight,
        )
        g, gradient_diagnostics = _combine_wdm_channel_gradients(
            short_grad, long_grad, gradient_balance
        )
        short_grad_norm = gradient_diagnostics["short_norm"]
        long_grad_norm = gradient_diagnostics["long_norm"]
        combined_grad_norm = gradient_diagnostics["combined_norm"]
        grad_cosine = gradient_diagnostics["raw_cosine"]
    finally:
        _release_context(short_context)
        _release_context(long_context)

    strict_short_fom = (
        desired_weight * short_desired
        - final_cross_weight * short_cross
        - final_reflect_weight * short_reflection
        - final_higher_mode_weight * short_higher_mode
    )
    strict_long_fom = (
        desired_weight * long_desired
        - final_cross_weight * long_cross
        - final_reflect_weight * long_reflection
        - final_higher_mode_weight * long_higher_mode
    )
    if objective_mode == "paper_minimax":
        selection_fom = float(fom)
        selection_metric = "wdm_paper_normalized_minimax_v1"
    else:
        selection_fom = wdm_worst_margin(strict_short_fom, strict_long_fom)
        selection_metric = WDM_SELECTION_METRIC

    LAST_PBS_METRICS.clear()
    LAST_PBS_METRICS.update({
        "fom_te": "",
        "fom_tm": "",
        "te_desired": "",
        "te_cross": "",
        "tm_desired": "",
        "tm_cross": "",
        "wdm_short_wavelength_um": float(short_wavelength),
        "wdm_long_wavelength_um": float(long_wavelength),
        "wdm_short_output_port": short_output_port,
        "wdm_long_output_port": long_output_port,
        "wdm_bei_design_reference_plane": bei_reference_plane,
        "wdm_bei_top_to_midplane_alpha_px": float(top_to_midplane_alpha),
        "wdm_bei_top_to_midplane_alpha_x_px": float(
            top_to_midplane_alpha_x if bei_reference_plane == "top" else 0.0
        ),
        "wdm_bei_top_to_midplane_alpha_y_px": float(
            top_to_midplane_alpha_y if bei_reference_plane == "top" else 0.0
        ),
        "wdm_short_fom": float(short_fom),
        "wdm_long_fom": float(long_fom),
        "wdm_short_selection_fom": float(strict_short_fom),
        "wdm_long_selection_fom": float(strict_long_fom),
        "wdm_short_desired": float(short_desired),
        "wdm_short_cross": float(short_cross),
        "wdm_long_desired": float(long_desired),
        "wdm_long_cross": float(long_cross),
        "wdm_short_band_wavelengths_um": ",".join(
            f"{value:.9g}" for value in short_context["wavelengths_um"]
        ),
        "wdm_long_band_wavelengths_um": ",".join(
            f"{value:.9g}" for value in long_context["wavelengths_um"]
        ),
        "wdm_short_band_min_desired": min(short_context["desired_band"]),
        "wdm_short_band_max_cross": max(short_context["cross_band"]),
        "wdm_long_band_min_desired": min(long_context["desired_band"]),
        "wdm_long_band_max_cross": max(long_context["cross_band"]),
        "wdm_short_reflection": float(short_reflection),
        "wdm_long_reflection": float(long_reflection),
        "wdm_short_higher_mode": float(short_higher_mode),
        "wdm_long_higher_mode": float(long_higher_mode),
        "wdm_desired_weight": float(desired_weight),
        "wdm_cross_weight": float(cross_weight),
        "wdm_reflect_weight": float(reflect_weight),
        "wdm_higher_mode_weight": float(higher_mode_weight),
        "wdm_final_cross_weight": float(final_cross_weight),
        "wdm_final_reflect_weight": float(final_reflect_weight),
        "wdm_final_higher_mode_weight": float(final_higher_mode_weight),
        "wdm_higher_mode_count": int(higher_mode_count),
        "wdm_higher_mode_span_y_um": float(higher_mode_span_y),
        "wdm_reflection_mode_count": int(reflection_mode_count),
        "wdm_reflection_mode_span_y_um": float(reflection_mode_span_y),
        "wdm_short_reflection_bands": ",".join(
            str(band) for band in short_context["reflection_bands"]
        ),
        "wdm_long_reflection_bands": ",".join(
            str(band) for band in long_context["reflection_bands"]
        ),
        "wdm_short_top_higher_mode_bands": ",".join(
            str(band) for band in short_context["top_higher_mode_bands"]
        ),
        "wdm_short_bottom_higher_mode_bands": ",".join(
            str(band) for band in short_context["bottom_higher_mode_bands"]
        ),
        "wdm_long_top_higher_mode_bands": ",".join(
            str(band) for band in long_context["top_higher_mode_bands"]
        ),
        "wdm_long_bottom_higher_mode_bands": ",".join(
            str(band) for band in long_context["bottom_higher_mode_bands"]
        ),
        "wdm_throughput_weight": float(throughput_weight),
        "wdm_final_throughput_weight": float(final_throughput_weight),
        "wdm_throughput_bonus": float(throughput_bonus),
        "wdm_margin_fom": float(margin_fom),
        "wdm_objective": objective_mode,
        "wdm_curriculum_enabled": bool(curriculum_enabled),
        "wdm_curriculum_stage": curriculum["stage"],
        "wdm_curriculum_progress": float(curriculum["progress"]),
        "wdm_step": int(current_step),
        "wdm_softmin_tau": float(tau) if objective_mode == "softmin" else "",
        "wdm_softmin_sum_weight": float(sum_weight) if objective_mode == "softmin" else "",
        "wdm_paper_band_samples": (
            int(paper_band_samples) if objective_mode == "paper_minimax" else ""
        ),
        "wdm_paper_target_error_scale": (
            float(paper_target_error_scale)
            if objective_mode == "paper_minimax" else ""
        ),
        "wdm_paper_crosstalk_scale": (
            float(paper_crosstalk_scale)
            if objective_mode == "paper_minimax" else ""
        ),
        "wdm_paper_smoothmax_tau": (
            float(paper_tau) if objective_mode == "paper_minimax" else ""
        ),
        "wdm_short_branch_weight": float(branch_short_weight),
        "wdm_long_branch_weight": float(branch_long_weight),
        "wdm_short_grad_norm": short_grad_norm,
        "wdm_long_grad_norm": long_grad_norm,
        "wdm_combined_grad_norm": combined_grad_norm,
        "wdm_grad_cosine": grad_cosine,
        "wdm_gradient_balance": gradient_diagnostics["mode"],
        "wdm_short_progress_dot": gradient_diagnostics["short_progress_dot"],
        "wdm_long_progress_dot": gradient_diagnostics["long_progress_dot"],
        "selection_fom": float(selection_fom),
        "selection_metric": selection_metric,
    })

    if transpose_model_image:
        # ``.T`` is a strided view; PyTorch's downstream ``view`` requires a
        # contiguous buffer when normalizing the adjoint gradient.
        g = np.ascontiguousarray(np.asarray(g).T)
    return fom, g


def polarizer_sim(struct_np, t, exp_name, prop_dir='te',
                  save_inter=False, interval=1, flag_last=False,
                  platform='soi'):
    import numpy as np
    import meep as mp
    import meep.adjoint as mpa
    import autograd.numpy as npa

    mp.verbosity(1)
    struct_np = np.asarray(struct_np, dtype=float)
    struct_np = np.nan_to_num(struct_np, nan=0.5, posinf=1.0, neginf=0.0)
    struct_np = np.clip(struct_np, 0.0, 1.0)
    struct_np = np.squeeze(struct_np)

    cfg = get_pbs_platform_config(platform)
    if struct_np.ndim == 1:
        expected_size = cfg.grid_nx * cfg.grid_ny
        if struct_np.size != expected_size:
            raise ValueError(
                f"polarizer_sim expected {expected_size} design values for platform '{platform}', "
                f"got {struct_np.size}."
            )
        struct_np = struct_np.reshape(cfg.grid_nx, cfg.grid_ny)
    elif struct_np.ndim != 2:
        raise ValueError(
            f"polarizer_sim expected a 2D structure grid after squeeze, got shape {struct_np.shape}."
        )

    pass_pol = "TE" if (prop_dir or "te").lower() != "tm" else "TM"
    reject_pol = "TM" if pass_pol == "TE" else "TE"
    objective_mode = os.environ.get("POLARIZER_OBJECTIVE", "polarizer").strip().lower()
    if objective_mode not in {"polarizer", "pbs", "softmin"}:
        raise ValueError(
            "POLARIZER_OBJECTIVE must be 'polarizer', 'pbs', or 'softmin', "
            f"got {objective_mode!r}."
        )
    base_reject_weight = float(os.environ.get("POLARIZER_REJECT_WEIGHT", "1.0"))
    base_reflect_weight = float(os.environ.get("POLARIZER_REFLECT_WEIGHT", "0.0"))
    try:
        t_cur = int(np.asarray(t).reshape(-1)[0])
    except Exception:
        t_cur = int(t)
    total_steps = int(float(os.environ.get("POLARIZER_TOTAL_STEPS", "50")))
    polarizer_step = max(0, total_steps - t_cur)
    reject_weight, reject_schedule = _scheduled_float_from_env(
        "POLARIZER_REJECT_SCHEDULE",
        base_reject_weight,
        polarizer_step,
    )
    reflect_weight, reflect_schedule = _scheduled_float_from_env(
        "POLARIZER_REFLECT_SCHEDULE",
        base_reflect_weight,
        polarizer_step,
    )
    # Checkpoint candidates must be compared with one invariant objective.  Use
    # the weights active at the end of the schedule rather than the current
    # weights, otherwise an early, easier stage can remain "best" forever.
    selection_reject_weight, _ = _scheduled_float_from_env(
        "POLARIZER_REJECT_SCHEDULE",
        base_reject_weight,
        total_steps,
    )
    selection_reflect_weight, _ = _scheduled_float_from_env(
        "POLARIZER_REFLECT_SCHEDULE",
        base_reflect_weight,
        total_steps,
    )
    if objective_mode not in {"pbs", "softmin"} and (reject_schedule or reflect_schedule):
        print(
            "[polarizer] dynamic weights: "
            f"step={polarizer_step} t={t_cur} "
            f"reject={reject_weight:g} reflect={reflect_weight:g}"
        )
    use_dump_port = os.environ.get("POLARIZER_USE_DUMP_PORT", "False").lower() in {
        "1", "true", "yes", "on"
    }
    use_dump_port = use_dump_port and abs(float(cfg.output_offset_y)) > 1e-12
    te_dump_weight = float(os.environ.get("POLARIZER_TE_DUMP_WEIGHT", "0.2"))
    tm_dump_weight = float(os.environ.get("POLARIZER_TM_DUMP_WEIGHT", "0.3"))
    pass_weight = 1.0
    softmin_tau = None
    softmin_sum_weight = None
    if objective_mode in {"pbs", "softmin"}:
        if not use_dump_port:
            raise ValueError(
                f"POLARIZER_OBJECTIVE={objective_mode} requires "
                "POLARIZER_USE_DUMP_PORT=True "
                "and a platform with two separated output ports."
            )
        if pass_pol != "TE":
            raise ValueError(
                f"POLARIZER_OBJECTIVE={objective_mode} currently defines "
                "TE->top and TM->bottom; "
                "use prop_dir='te'."
            )
        if objective_mode == "softmin":
            # Comparable, unit-scale branches. The soft minimum automatically
            # emphasizes whichever polarization is currently worse.
            pass_weight = 1.0
            te_dump_weight = float(os.environ.get("POLARIZER_SOFTMIN_TE_CROSS_WEIGHT", "0.5"))
            tm_dump_weight = 1.0
            reject_weight = float(os.environ.get("POLARIZER_SOFTMIN_TM_CROSS_WEIGHT", "1.0"))
            softmin_tau = float(os.environ.get("POLARIZER_SOFTMIN_TAU", "0.1"))
            softmin_sum_weight = float(os.environ.get("POLARIZER_SOFTMIN_SUM_WEIGHT", "0.2"))
        else:
            # Generalized PBS/dump-port objective with independent weights:
            #   TE_through*TE_top + TM_dump*TM_bottom
            #   - TE_cross*TE_bottom - TM_cross*TM_top
            pbs_cross_weight = float(
                os.environ.get("POLARIZER_PBS_CROSS_WEIGHT", str(cfg.cross_weight))
            )
            pass_weight = float(os.environ.get("POLARIZER_PBS_TE_THROUGH_WEIGHT", "1.0"))
            tm_dump_weight = float(os.environ.get("POLARIZER_PBS_TM_DUMP_WEIGHT", "1.0"))
            te_dump_weight = float(
                os.environ.get("POLARIZER_PBS_TE_CROSS_WEIGHT", str(pbs_cross_weight))
            )
            reject_weight = float(
                os.environ.get("POLARIZER_PBS_TM_CROSS_WEIGHT", str(pbs_cross_weight))
            )
        selection_reject_weight = reject_weight
        reflect_weight = 0.0
        selection_reflect_weight = 0.0
        reject_schedule = ""
        reflect_schedule = ""
        if objective_mode == "softmin":
            print(
                "[polarizer] using branch-balanced soft-min objective: "
                f"S_TE=TE_top-{te_dump_weight:g}*TE_bottom, "
                f"S_TM=TM_bottom-{reject_weight:g}*TM_top, "
                f"tau={softmin_tau:g} sum_weight={softmin_sum_weight:g}"
            )
        else:
            print(
                "[polarizer] using weighted PBS objective: "
                f"{pass_weight:g}*TE_top + {tm_dump_weight:g}*TM_bottom "
                f"- {te_dump_weight:g}*TE_bottom - {reject_weight:g}*TM_top"
            )
    if use_dump_port:
        if objective_mode not in {"pbs", "softmin"}:
            print(
                "[polarizer] using dump port objective: "
                f"TE_top - {te_dump_weight:g}*TE_bottom "
                f"- {reject_weight:g}*TM_top + {tm_dump_weight:g}*TM_bottom"
            )
    objective_wavelengths_um, objective_weights = get_objective_wavelengths(cfg)

    def _safe_reset():
        try:
            mp.reset_meep()
        except Exception:
            pass

    _env_max_run_time = os.environ.get("PBS_MAX_RUN_TIME", "").strip()
    maximum_run_time = float(_env_max_run_time) if _env_max_run_time else 200.0

    def _run_pol(
        pol,
        top_scale=1.0,
        bottom_scale=0.0,
        reflect_scale=0.0,
        measure_reflection=False,
    ):
        fom_acc = 0.0
        grad_acc = np.zeros_like(struct_np, dtype=float)
        top_acc = 0.0
        bottom_acc = 0.0
        refl_acc = 0.0
        for wavelength_um, weight in zip(objective_wavelengths_um, objective_weights):
            _safe_reset()
            fcen = 1 / wavelength_um
            sim_data = build_pbs_simulation(mp, mpa, struct_np, pol, platform=cfg.name, fcen=fcen)
            sim = sim_data["sim"]
            design_region = sim_data["design_region"]
            parity = sim_data["parity"]
            flattened_array = sim_data["flattened_weights"]
            port_source, port_top, port_bottom = build_pbs_ports(
                mp, mpa, sim, cfg, parity, pol, fcen
            )
            ob_list = [port_source, port_top]
            include_reflection = reflect_scale != 0.0 or measure_reflection
            # Keep the positional objective arguments stable: reflection is the
            # fourth argument, so a zero-weight bottom monitor must still occupy
            # the third slot when reflection is measured only for selection.
            include_bottom = abs(float(bottom_scale)) > 1e-15 or include_reflection
            if include_bottom:
                ob_list.append(port_bottom)
            if include_reflection:
                layout = get_transverse_port_layout(cfg)
                source_volume = get_monitor_volume(
                    mp,
                    cfg,
                    cfg.monitor_x_in,
                    layout["input_center_y"],
                    layout["input_monitor_span_y"],
                )
                source_band = select_pol_band(mp, sim, cfg, fcen, source_volume, pol, parity)
                port_reflect = mpa.EigenmodeCoefficient(
                    sim,
                    source_volume,
                    mode=source_band,
                    forward=False,
                    eig_parity=parity,
                )
                ob_list.append(port_reflect)

            def J(source_coef, top_coef, bottom_coef=None, reflect_coef=None):
                denom = source_coef + 1e-12
                top_trans = npa.abs(top_coef / denom) ** 2
                obj = top_scale * top_trans
                if bottom_coef is not None:
                    bottom_trans = npa.abs(bottom_coef / denom) ** 2
                    obj = obj + bottom_scale * bottom_trans
                if reflect_coef is None:
                    return obj
                refl = npa.abs(reflect_coef / denom) ** 2
                return obj + reflect_scale * refl

            opt = mpa.OptimizationProblem(
                simulation=sim,
                objective_functions=J,
                objective_arguments=ob_list,
                design_regions=[design_region],
                fcen=fcen,
                df=0,
                nf=1,
                maximum_run_time=maximum_run_time,
            )

            opt.update_design([flattened_array])
            fom, g = opt([flattened_array])
            grad = project_design_gradient_to_structure(
                g, cfg, struct_np.shape, struct=struct_np
            )
            grad = np.asarray(grad, dtype=float).reshape(struct_np.shape)
            fom_acc += weight * float(fom[0])
            grad_acc += weight * grad

            try:
                coeffs = opt.get_objective_arguments()
                s = float(np.abs(np.asarray(coeffs[0]).flatten()[0]))
                top = float(np.abs(np.asarray(coeffs[1]).flatten()[0]))
                top_acc += weight * (top / (s + 1e-12)) ** 2
                next_idx = 2
                if include_bottom and len(coeffs) > next_idx:
                    bottom = float(np.abs(np.asarray(coeffs[next_idx]).flatten()[0]))
                    bottom_acc += weight * (bottom / (s + 1e-12)) ** 2
                    next_idx += 1
                if include_reflection and len(coeffs) > next_idx:
                    refl = float(np.abs(np.asarray(coeffs[next_idx]).flatten()[0]))
                    refl_acc += weight * (refl / (s + 1e-12)) ** 2
            except Exception:
                pass

        return fom_acc, grad_acc, top_acc, bottom_acc, refl_acc

    _safe_reset()
    pass_fom, pass_grad, pass_top, pass_bottom, pass_refl = _run_pol(
        pass_pol,
        top_scale=pass_weight,
        bottom_scale=-te_dump_weight if use_dump_port else 0.0,
    )
    _safe_reset()
    reject_fom, reject_grad, reject_top, reject_bottom, reject_refl = _run_pol(
        reject_pol,
        top_scale=reject_weight,
        bottom_scale=-tm_dump_weight if use_dump_port else 0.0,
        reflect_scale=reflect_weight,
        measure_reflection=abs(selection_reflect_weight) > 1e-15,
    )

    if objective_mode == "softmin":
        branch_te = pass_fom
        branch_tm = -reject_fom
        fom, branch_te_weight, branch_tm_weight = _softmin_two(
            branch_te,
            branch_tm,
            softmin_tau,
            softmin_sum_weight,
        )
        g = branch_te_weight * pass_grad - branch_tm_weight * reject_grad
    else:
        fom = pass_fom - reject_fom
        g = pass_grad - reject_grad

    LAST_PBS_METRICS.clear()
    if use_dump_port:
        fom_te_metric = pass_weight * pass_top - te_dump_weight * pass_bottom
        if objective_mode in {"pbs", "softmin"}:
            fom_tm_metric = tm_dump_weight * reject_bottom - reject_weight * reject_top
        else:
            fom_tm_metric = reject_top - tm_dump_weight * reject_bottom
    else:
        fom_te_metric = pass_top
        fom_tm_metric = reject_top
    if objective_mode == "softmin":
        selection_fom = float(fom)
    else:
        selection_fom = _polarizer_selection_fom(
            pass_top=pass_top,
            pass_bottom=pass_bottom,
            reject_top=reject_top,
            reject_bottom=reject_bottom,
            reject_reflection=reject_refl,
            reject_weight=selection_reject_weight,
            reflect_weight=selection_reflect_weight,
            pass_weight=pass_weight,
            te_dump_weight=te_dump_weight,
            tm_dump_weight=tm_dump_weight,
            use_dump_port=use_dump_port,
        )
    LAST_PBS_METRICS.update({
        "fom_te": float(fom_te_metric) if pass_pol == "TE" else float(fom_tm_metric),
        "fom_tm": float(fom_te_metric) if pass_pol == "TM" else float(fom_tm_metric),
        "te_desired": float(pass_top) if pass_pol == "TE" else float(reject_top),
        "te_cross": float(pass_bottom) if pass_pol == "TE" and use_dump_port else (
            float(reject_refl) if reject_pol == "TE" else ""
        ),
        "tm_desired": (
            float(reject_bottom)
            if objective_mode in {"pbs", "softmin"} and reject_pol == "TM"
            else (float(pass_top) if pass_pol == "TM" else float(reject_top))
        ),
        "tm_cross": (
            float(reject_top)
            if objective_mode in {"pbs", "softmin"} and reject_pol == "TM"
            else (
                float(pass_bottom) if pass_pol == "TM" and use_dump_port else (
                    float(reject_bottom) if reject_pol == "TM" and use_dump_port else (
                        float(reject_refl) if reject_pol == "TM" else ""
                    )
                )
            )
        ),
        "polarizer_objective": objective_mode,
        "polarizer_reject_weight": float(reject_weight),
        "polarizer_reflect_weight": float(reflect_weight),
        "polarizer_te_dump_weight": float(te_dump_weight) if use_dump_port else "",
        "polarizer_tm_dump_weight": float(tm_dump_weight) if use_dump_port else "",
        "polarizer_pass_weight": float(pass_weight),
        "softmin_tau": "" if softmin_tau is None else float(softmin_tau),
        "softmin_sum_weight": "" if softmin_sum_weight is None else float(softmin_sum_weight),
        "softmin_te_branch_weight": "" if objective_mode != "softmin" else float(branch_te_weight),
        "softmin_tm_branch_weight": "" if objective_mode != "softmin" else float(branch_tm_weight),
        "selection_fom": float(selection_fom),
        "selection_reject_weight": float(selection_reject_weight),
        "selection_reflect_weight": float(selection_reflect_weight),
    })

    return fom, g
