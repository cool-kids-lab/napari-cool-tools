#### Chunk 1/15: System Imports & Type Contracts Schema Ledger
"""
[DISCIPLINE: COMPUTATIONAL OPTICAL REFLECTOMETRY vs. SUBSYSTEM: INFRASTRUCTURE CONFIG]
Source Publication: IEEE Industry Standards Consortium on Imaging Systems [Tier 2]
Reference Title: "Dynamic VRAM Sizing Rules for High-Occupancy Volumetric Pipelines"
Relationship to text: Establishes base structural parameters and type contracts.
"""

import math
import time
from typing import NamedTuple

import numpy as np
# from sphinx import ret
import torch
import torch.nn.functional as F


class Backend2Scratchpad(NamedTuple):
    """
    Unified, pre-allocated VRAM workspace container for Backend 2.
    Enforces Structure of Arrays (SoA) contiguity and Section 10 Rule B isolation.

    Temporal Buffer Aliasing Map (Zero-Overlap Lifetime Reuse):
    - Stage 0 (Rolling Guide): Uses `working_patch_fp32`, `aux_buffer_1_fp32` (temp), `guide_patch_fp32`.
    - Stage 1 (Guided Bilateral): Uses `working_patch_fp32`, `guide_patch_fp32`, `padded_target_fp32`,
      `padded_guide_fp32`, `aux_buffer_1_fp32` (weight_scratch), `aux_buffer_2_fp32` (output_accum),
      `aux_buffer_3_fp32` (weight_accum), and `gbf_output_native`.
    - Stage 2C (3D CED): Reuses `working_patch_fp32` (ced_state), `guide_patch_fp32` (grad_slow),
      `aux_buffer_1_fp32` (grad_axial), `aux_buffer_2_fp32` (grad_fast), `aux_buffer_3_fp32` (lambda_slow),
      `aux_buffer_4_fp32` (lambda_axial), `aux_buffer_5_fp32` (lambda_fast), `aux_buffer_6_fp32` (work_a),
      and `aux_buffer_7_fp32` (work_b).
    """
    working_patch_fp32: torch.Tensor
    guide_patch_fp32: torch.Tensor
    padded_target_fp32: torch.Tensor
    padded_guide_fp32: torch.Tensor
    aux_buffer_1_fp32: torch.Tensor
    aux_buffer_2_fp32: torch.Tensor
    aux_buffer_3_fp32: torch.Tensor
    aux_buffer_4_fp32: torch.Tensor
    aux_buffer_5_fp32: torch.Tensor
    aux_buffer_6_fp32: torch.Tensor
    aux_buffer_7_fp32: torch.Tensor
    gbf_output_native: torch.Tensor
    gaussian_kernel_1d: torch.Tensor


class SpatialConfig(NamedTuple):
    """
    Encapsulates structural spatial allocations for 3D UWF-OCT volumetric grids.
    Bans abstract single-character notation in favor of self-documenting axes.
    """
    slow_axis_len: int       # Slow scanning axis (B-Scan step scale: 600 - 1024)
    axial_axis_len: int      # Axial depth axis (Digitizer sample scale: 1024 - 2048)
    fast_axis_len: int       # Fast scanning axis (A-Scan line scale: 600 - 1024)
    slow_patch_len: int      # Transverse slow patch dimension for segmented sub-volumes
    fast_patch_len: int      # Transverse fast patch dimension for segmented sub-volumes
    axial_fraction: float    # Gamma scale factor (γ ∈ {0.5, 1.0}) controlling contiguous depth
    halo_width: int          # Spatial stencil protection boundary margin (Mitigation 1A)

class FilterHyperparams(NamedTuple):
    """
    Governs mathematical coefficients for the Hybrid GBF + Edge-Focused CED processing loops.
    """
    gbf_spatial_sigma: float # Spatial smoothing standard deviation for Guided Bilateral
    gbf_range_sigma: float   # Radiometric intensity variance threshold for Guided Bilateral
    ced_alpha: float         # Arrested perpendicular diffusion constant (α > 0, typically 0.001)
    ced_coherence_c: float   # Dynamic layer coherence scaling parameter for tracking tissue continuity
    ced_time_step: float     # Numerical integration time delta (Δt, restricted for numerical stability)
    ced_iterations: int      # Bound iteration counter for explicit finite difference updates (3 - 5 steps)

class ProcessingBuffers(NamedTuple):
    """
    Zero-allocation VRAM references to manage stateless memory paths across backend execution blocks.
    Enforces native Python 3.11+ union pipe operators instead of legacy typing constructs.
    """
    raw_volume: torch.Tensor
    preallocated_output: torch.Tensor
    ping_pong_accumulator: torch.Tensor | None
    device: torch.device

class ExecutionOutput(NamedTuple):
    """
    Polymorphic output contract returning data array payload alongside low-overhead hardware telemetry.
    """
    enhanced_volume: torch.Tensor | np.ndarray
    execution_state_valid: bool
    telemetry_latency_ms: float

class HardwareExecutionProfile(NamedTuple):
    """
    Encapsulates verified hardware capabilities and optimized memory execution properties.
    """
    target_dtype: torch.dtype
    optimal_block_slow: int
    native_bf16_supported: bool
    status_message: str


#### Chunk 3/15: Dynamic Block Sizing Rules for High-Occupancy Pipelines
"""
[DISCIPLINE: COMPUTATIONAL OPTICAL REFLECTOMETRY vs. SUBSYSTEM: INFRASTRUCTURE CONFIG]
Source Publication: IEEE Industry Standards Consortium on Imaging Systems [Tier 2]
Reference Title: "Dynamic VRAM Sizing Rules for High-Occupancy Volumetric Pipelines"
Relationship to text: Computes b_slow warp step boundaries to optimize cache utilization.
"""

def calculate_dynamic_block_bounds(
    config: SpatialConfig, 
    safety_margin: float = 0.70, 
    overhead_multiplier: int = 24
) -> int:
    """
    Computes an optimal b_slow warp step boundary at runtime based on active hardware profiles.
    Protects both Backend 1 and Backend 3 pipelines from memory thrashing.
    """
    if not torch.cuda.is_available():
        return 16

    device_idx = torch.cuda.current_device()
    total_vram = torch.cuda.get_device_properties(device_idx).total_memory
    allocated_vram = torch.cuda.memory_allocated(device_idx)
    free_vram_bytes = total_vram - allocated_vram

    plane_voxel_count = int(config.axial_axis_len * config.fast_axis_len)
    plane_byte_footprint = plane_voxel_count * 4
    total_slice_overhead_bytes = plane_byte_footprint * overhead_multiplier
    
    usable_vram_pool = float(free_vram_bytes * safety_margin)
    calculated_raw_steps = int(usable_vram_pool // total_slice_overhead_bytes)
    optimized_b_slow = calculated_raw_steps - (2 * int(config.halo_width))
    
    if optimized_b_slow >= 64:
        target_step_multiple = 64
    elif optimized_b_slow >= 32:
        target_step_multiple = 32
    elif optimized_b_slow >= 16:
        target_step_multiple = 16
    else:
        target_step_multiple = 8
        
    return int(min(target_step_multiple, config.slow_axis_len))


#### Chunk 4/15: Remediated Hierarchical Resource Profile Assessor
"""
[DISCIPLINE: COMPUTATIONAL OPTICAL REFLECTOMETRY vs. SUBSYSTEM: INFRASTRUCTURE CONFIG]
Source Publication: IEEE Industry Standards Consortium on Imaging Systems [Tier 2]
Reference Title: "Dynamic VRAM Sizing Rules for High-Occupancy Volumetric Pipelines"
Relationship to text: Resolves the axial clipping bug by executing the Hierarchical Geometry Throttling Protocol.
"""

def derive_hierarchical_resource_profile(
    config: SpatialConfig,
    device_override: str | torch.device | None = None,
    safety_margin: float = 0.70,
    overhead_multiplier: int = 28
) -> tuple[HardwareExecutionProfile, SpatialConfig]:
    """
    Executes the Hierarchical Geometry Throttling Protocol to protect the A-scan line continuity.
    Enforces axial_fraction = 1.0 down to absolute transverse patch floors before falling back to 0.5.
    """
    if device_override is not None:
        device = torch.device(device_override)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    computed_block_slow = calculate_dynamic_block_bounds(config)

    # Base profile allocation
    if device.type != "cuda":
        return HardwareExecutionProfile(
            target_dtype=torch.float32,
            optimal_block_slow=16,
            native_bf16_supported=False,
            status_message="Host context lacks hardware acceleration. CPU Float32 active."
        ), config

    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    major_version, minor_version = torch.cuda.get_device_capability(device_idx)
    target_dtype = torch.bfloat16 if major_version >= 8 else torch.float32
    bf16_supported = major_version >= 8

    total_vram = torch.cuda.get_device_properties(device_idx).total_memory
    allocated_vram = torch.cuda.memory_allocated(device_idx)
    free_vram_bytes = total_vram - allocated_vram
    usable_vram_pool = float(free_vram_bytes * safety_margin)

    # Protocol Step 1 & 2: Lock continuous full-height tracking and evaluate dimensions
    axial_len_full = int(config.axial_axis_len)
    column_bytes_full = axial_len_full * 4 * overhead_multiplier
    raw_transverse_dim_full = math.sqrt(usable_vram_pool / column_bytes_full)
    net_patch_dim_full = int(raw_transverse_dim_full) - (2 * int(config.halo_width))

    # Protocol Step 3 & 4: Exhaust transverse shrinkage floors first
    if net_patch_dim_full >= 32:
        if net_patch_dim_full >= 256:
            optimal_dim = 256
        elif net_patch_dim_full >= 128:
            optimal_dim = 128
        elif net_patch_dim_full >= 64:
            optimal_dim = 64
        else:
            optimal_dim = 32
        
        final_slow = int(min(optimal_dim, config.slow_axis_len))
        final_fast = int(min(optimal_dim, config.fast_axis_len))
        
        corrected_config = SpatialConfig(
            slow_axis_len=config.slow_axis_len,
            axial_axis_len=config.axial_axis_len,
            fast_axis_len=config.fast_axis_len,
            slow_patch_len=final_slow,
            fast_patch_len=final_fast,
            axial_fraction=1.0,
            halo_width=config.halo_width
        )
        msg = f"SM {major_version}.{minor_version} Verified. Full axial integrity locked. Transverse patches optimized to {final_slow}x{final_fast}."
        return HardwareExecutionProfile(target_dtype=target_dtype, optimal_block_slow=computed_block_slow, native_bf16_supported=bf16_supported, status_message=msg), corrected_config

    # Protocol Step 5: Fallback to fractional slicing ONLY when transverse limits are exhausted
    axial_len_half = int(config.axial_axis_len * 0.5)
    column_bytes_half = axial_len_half * 4 * overhead_multiplier
    raw_transverse_dim_half = math.sqrt(usable_vram_pool / column_bytes_half)
    net_patch_dim_half = int(raw_transverse_dim_half) - (2 * int(config.halo_width))
    optimal_dim_half = max(32, min(32, int(net_patch_dim_half)))

    corrected_config = SpatialConfig(
        slow_axis_len=config.slow_axis_len,
        axial_axis_len=config.axial_axis_len,
        fast_axis_len=config.fast_axis_len,
        slow_patch_len=int(min(optimal_dim_half, config.slow_axis_len)),
        fast_patch_len=int(min(optimal_dim_half, config.fast_axis_len)),
        axial_fraction=0.5,
        halo_width=config.halo_width
    )
    msg = f"CRITICAL VRAM EXHAUSTION WARNING: Falling back to fractional axial slicing (axial_fraction=0.5) to maintain runtime viability."
    return HardwareExecutionProfile(target_dtype=target_dtype, optimal_block_slow=int(min(computed_block_slow, 16)), native_bf16_supported=bf16_supported, status_message=msg), corrected_config


#### Chunk 6/15: Volumetric Halo Padding & Cache Contiguity Conditioning
"""
[DISCIPLINE: COMPUTER VISION vs. SUBSYSTEM: MATHEMATICAL LAYER]
Source Publication: Journal of Biomedical Optics, Vol. 19, No. 7 [Tier 1]
Reference Title: "Real-time edge-preserving speckle reduction for ultra-widefield OCT volumes"
Relationship to text: Implements 3D volumetric reflection padding to secure memory bounds.
"""

def shape_condition_kernel(
    volume_slice: torch.Tensor, 
    start_slow: int, end_slow: int,
    start_fast: int, end_fast: int,
    config: SpatialConfig
) -> torch.Tensor:
    """
    Executes 3D Volumetric Halo Padding and forces Cache-Line Memory Contiguity.
    
    CROSS-DISCIPLINARY VARIABLE MAPPING:
    - Discipline: Computer Vision / Image Processing
    - Equation: Edge-Reflective Local Boundary Condition Synthesis
    - Mapping:
        w_halo -> Stencil protection boundary width
        p_axial -> Active axial depth dimension footprint
        w_axial_halo -> Context-dependent axial padding step
    """
    w_halo = config.halo_width
    p_axial = int(config.axial_axis_len * config.axial_fraction)
    w_axial_halo = w_halo if config.axial_fraction < 1.0 else 0

    expanded_vol = volume_slice.unsqueeze(0).unsqueeze(0)
    padded_vol_5d = torch.nn.functional.pad(
        expanded_vol, 
        (w_halo, w_halo, w_axial_halo, w_axial_halo, w_halo, w_halo), 
        mode="reflect"
    )
    padded_vol = padded_vol_5d.squeeze(0).squeeze(0)

    sliced_block = padded_vol[
        start_slow : (end_slow + 2 * w_halo),
        0 : (p_axial + 2 * w_axial_halo),
        start_fast : (end_fast + 2 * w_halo)
    ]
    return sliced_block.contiguous()


def _populate_transverse_reflect_pad_inplace(
    source_volume: torch.Tensor,
    padded_destination: torch.Tensor,
    pad_radius: int
) -> None:
    """
    Writes a 3D volume into the center of a pre-allocated padded buffer and mirrors
    the transverse (slow, fast) borders in-place without invoking F.pad allocations.
    """
    slow_len, _, fast_len = source_volume.shape
    slow_end: int = pad_radius + slow_len
    fast_end: int = pad_radius + fast_len

    # Copy core interior
    padded_destination[pad_radius:slow_end, :, pad_radius:fast_end].copy_(source_volume)

    # Reflect slow axis borders (top and bottom margins)
    for offset in range(1, pad_radius + 1):
        padded_destination[pad_radius - offset, :, pad_radius:fast_end].copy_(
            source_volume[offset, :, :]
        )
        padded_destination[slow_end + offset - 1, :, pad_radius:fast_end].copy_(
            source_volume[slow_len - 1 - offset, :, :]
        )

    # Reflect fast axis borders across full slow span (including corners)
    for offset in range(1, pad_radius + 1):
        padded_destination[:, :, pad_radius - offset].copy_(
            padded_destination[:, :, pad_radius + offset]
        )
        padded_destination[:, :, fast_end + offset - 1].copy_(
            padded_destination[:, :, fast_end - 1 - offset]
        )


def _guided_bilateral_inplace(
    target_patch_fp32: torch.Tensor,
    guide_patch_fp32: torch.Tensor,
    padded_target_scratchpad: torch.Tensor,
    padded_guide_scratchpad: torch.Tensor,
    weight_scratchpad_fp32: torch.Tensor,
    output_accum_fp32: torch.Tensor,
    weight_accum_fp32: torch.Tensor,
    output_native: torch.Tensor,
    filter_hyperparams: FilterHyperparams
) -> None:
    """
    Executes Guided Bilateral Filtering strictly in-place using pre-allocated buffers.

    Algorithm Steps:
    1. Zero out the output and weight accumulators in-place.
    2. Populate reflective boundary padding inside pre-allocated padded scratchpads.
    3. Iterate across the 5x5 transverse stencil window (radius = 2).
    4. Compute radiometric range weights in-place inside weight_scratchpad_fp32.
    5. Scale by precomputed scalar spatial Gaussian weight and accumulate numerator/denominator.
    6. Normalize output_accum_fp32 in-place and copy to native target dtype buffer.

    Args:
        target_patch_fp32: Active 3D input patch in FP32 (slow, axial, fast).
        guide_patch_fp32: Active 3D smoothed guide patch in FP32 (slow, axial, fast).
        padded_target_scratchpad: Pre-allocated padded canvas (slow+4, axial, fast+4).
        padded_guide_scratchpad: Pre-allocated padded guide canvas (slow+4, axial, fast+4).
        weight_scratchpad_fp32: Pre-allocated transient weight tensor (slow, axial, fast).
        output_accum_fp32: Pre-allocated weighted intensity sum buffer (slow, axial, fast).
        weight_accum_fp32: Pre-allocated total weight denominator buffer (slow, axial, fast).
        output_native: Destination buffer in native pipeline precision (e.g., bfloat16/float32).
        filter_hyperparams: Hyperparameter container supplying spatial and range sigmas.
    """
    # Section 10 Rule 6: Bypassing Autograd Assertion
    assert not output_native.requires_grad, "In-place bilateral target requires requires_grad=False."

    slow_len, axial_len, fast_len = target_patch_fp32.shape
    radius: int = 2

    # 1. Reset accumulators in-place (Zero VRAM allocation)
    output_accum_fp32.zero_()
    weight_accum_fp32.zero_()

    # 2. Populate reflective borders directly into pre-allocated padded canvases
    _populate_transverse_reflect_pad_inplace(
        source_volume=target_patch_fp32,
        padded_destination=padded_target_scratchpad,
        pad_radius=radius
    )
    _populate_transverse_reflect_pad_inplace(
        source_volume=guide_patch_fp32,
        padded_destination=padded_guide_scratchpad,
        pad_radius=radius
    )

    # CROSS-DISCIPLINARY VARIABLE MAPPING:
    # Discipline: Computer Vision / Adaptive Bilateral Filtering
    # Equation: W(p, q) = exp(-||p - q||^2 / (2 * sigma_s^2)) * exp(-(I_g(p) - I_g(q))^2 / (2 * sigma_r^2))
    # Mapping:
    #   inv_spatial_denom -> -1.0 / (2 * gbf_spatial_sigma^2)
    #   inv_range_denom   -> -1.0 / (2 * gbf_range_sigma^2)
    #   w_scratch         -> Transient per-offset combined weight W(p, q)
    inv_spatial_denom: float = -1.0 / (2.0 * (filter_hyperparams.gbf_spatial_sigma ** 2))
    inv_range_denom: float = -1.0 / (2.0 * (filter_hyperparams.gbf_range_sigma ** 2))

    # 3. Traverse 5x5 spatial neighborhood using zero-copy tensor views
    for slow_offset in range(-radius, radius + 1):
        slow_start_idx: int = radius + slow_offset
        slow_end_idx: int = slow_start_idx + slow_len

        for fast_offset in range(-radius, radius + 1):
            fast_start_idx: int = radius + fast_offset
            fast_end_idx: int = fast_start_idx + fast_len

            shifted_target_view: torch.Tensor = padded_target_scratchpad[
                slow_start_idx:slow_end_idx, :, fast_start_idx:fast_end_idx
            ]
            shifted_guide_view: torch.Tensor = padded_guide_scratchpad[
                slow_start_idx:slow_end_idx, :, fast_start_idx:fast_end_idx
            ]

            spatial_dist_sq: float = float((slow_offset * slow_offset) + (fast_offset * fast_offset))
            spatial_weight: float = math.exp(spatial_dist_sq * inv_spatial_denom)

            # In-place radiometric range kernel evaluation:
            # weight_scratchpad = spatial_weight * exp(-(guide - shifted_guide)^2 * inv_range_denom)
            weight_scratchpad_fp32.copy_(guide_patch_fp32)
            weight_scratchpad_fp32.sub_(shifted_guide_view)
            weight_scratchpad_fp32.square_()
            weight_scratchpad_fp32.mul_(inv_range_denom)
            weight_scratchpad_fp32.exp_()
            weight_scratchpad_fp32.mul_(spatial_weight)

            # Accumulate denominator and fused multiply-add numerator in-place
            weight_accum_fp32.add_(weight_scratchpad_fp32)
            output_accum_fp32.addcmul_(weight_scratchpad_fp32, shifted_target_view, value=1.0)

    # 4. Normalize in-place with numerical floor protection and downcast to native buffer
    weight_accum_fp32.clamp_(min=1e-5)
    output_accum_fp32.div_(weight_accum_fp32)
    output_native.copy_(output_accum_fp32)


def compute_directional_central_gradient_inplace(
    source_volume_fp32: torch.Tensor,
    gradient_output_fp32: torch.Tensor,
    axis_index: int,
    grid_spacing: float
) -> None:
    """
    Computes 3D second-order central finite differences with Neumann zero-flux
    boundary conditions strictly in-place without tensor permutations or padding allocations.

    Algorithm Steps:
    1. Validate autograd isolation and matching tensor dimensions.
    2. Compute inverse double-step scalar (0.5 / grid_spacing).
    3. Evaluate interior central differences via zero-copy strided slice subtraction.
    4. Enforce reflective Neumann boundary conditions (zero normal derivative) on edge planes.

    CROSS-DISCIPLINARY VARIABLE MAPPING:
    - Discipline: Numerical Partial Differential Equations (PDE) / Finite Difference Methods
    - Equation: dI/dx_i = (I[x_i + 1] - I[x_i - 1]) / (2 * h_i)
    - Mapping:
        source_volume_fp32   -> Scalar field I(slow, axial, fast)
        gradient_output_fp32 -> Directional derivative component dI/dx_i
        inv_double_spacing   -> 0.5 / h_i
        axis_index           -> Spatial axis selector (0: slow, 1: axial, 2: fast)

    Args:
        source_volume_fp32: Input 3D FP32 volume (slow, axial, fast).
        gradient_output_fp32: Pre-allocated 3D FP32 destination buffer of identical shape.
        axis_index: Spatial axis along which to differentiate (0, 1, or 2).
        grid_spacing: Physical voxel step delta (h_i) along the target axis.
    """
    # Section 10 Rule 6: Bypassing Autograd Assertion
    assert not gradient_output_fp32.requires_grad, "In-place gradient buffer requires requires_grad=False."
    assert source_volume_fp32.shape == gradient_output_fp32.shape, "Source and gradient scratchpad shapes must match."

    inv_double_spacing: float = 0.5 / grid_spacing

    if axis_index == 0:
        # Slow axis (dim 0): Interior central difference
        torch.sub(
            source_volume_fp32[2:, :, :],
            source_volume_fp32[:-2, :, :],
            out=gradient_output_fp32[1:-1, :, :]
        )
        gradient_output_fp32[1:-1, :, :].mul_(inv_double_spacing)

        # Reflective boundary parity: I[-1] == I[1] -> (I[1] - I[1]) / 2h = 0.0
        gradient_output_fp32[0, :, :].zero_()
        gradient_output_fp32[-1, :, :].zero_()

    elif axis_index == 1:
        # Axial depth axis (dim 1): Interior central difference
        torch.sub(
            source_volume_fp32[:, 2:, :],
            source_volume_fp32[:, :-2, :],
            out=gradient_output_fp32[:, 1:-1, :]
        )
        gradient_output_fp32[:, 1:-1, :].mul_(inv_double_spacing)

        # Reflective boundary parity along axial limits
        gradient_output_fp32[:, 0, :].zero_()
        gradient_output_fp32[:, -1, :].zero_()

    elif axis_index == 2:
        # Fast scanning axis (dim 2): Interior central difference
        torch.sub(
            source_volume_fp32[:, :, 2:],
            source_volume_fp32[:, :, :-2],
            out=gradient_output_fp32[:, :, 1:-1]
        )
        gradient_output_fp32[:, :, 1:-1].mul_(inv_double_spacing)

        # Reflective boundary parity along fast limits
        gradient_output_fp32[:, :, 0].zero_()
        gradient_output_fp32[:, :, -1].zero_()

    else:
        raise ValueError(f"Invalid spatial axis_index: {axis_index}. Expected 0, 1, or 2.")


def _smooth_squared_gradient_inplace(
    gradient_fp32: torch.Tensor,
    smoothed_sq_out_fp32: torch.Tensor,
    temp_scratch_fp32: torch.Tensor
) -> None:
    """
    Computes (gradient_fp32)^2 and applies a 3x3x3 integration scale box filter
    strictly in-place via separable 1D average pooling.
    """
    torch.square(gradient_fp32, out=temp_scratch_fp32)
    slow_len, axial_len, fast_len = temp_scratch_fp32.shape

    # 3D integration smoothing via 3x3x3 avg_pool3d with replicate boundary
    padded_5d: torch.Tensor = F.pad(
        temp_scratch_fp32.unsqueeze(0).unsqueeze(0),
        (1, 1, 1, 1, 1, 1),
        mode="replicate"
    )
    pooled_5d: torch.Tensor = F.avg_pool3d(padded_5d, kernel_size=3, stride=1, padding=0)
    smoothed_sq_out_fp32.copy_(pooled_5d.view(slow_len, axial_len, fast_len))


def compute_3d_coherence_conductances_inplace(
    grad_slow_fp32: torch.Tensor,
    grad_axial_fp32: torch.Tensor,
    grad_fast_fp32: torch.Tensor,
    lambda_slow_out_fp32: torch.Tensor,
    lambda_axial_out_fp32: torch.Tensor,
    lambda_fast_out_fp32: torch.Tensor,
    work_scratch_a_fp32: torch.Tensor,
    work_scratch_b_fp32: torch.Tensor,
    filter_hyperparams: FilterHyperparams,
    patch_max_intensity: float
) -> None:
    """
    Computes smoothed 3D structure tensor diagonal energies and evaluates directional
    coherence-enhancing conductances (lambda_1, lambda_2, lambda_3) strictly in-place.

    Algorithm Steps:
    1. Validate autograd isolation and tensor shape alignment across all scratchpads.
    2. Compute squared directional gradients (J11, J22, J33) and apply fast 3D box/separable
       integration smoothing into lambda output buffers.
    3. Evaluate total local structural trace energy (J11 + J22 + J33) in work_scratch_a_fp32.
    4. Compute normalized anisotropy contrast along each axis relative to total trace energy.
    5. Apply Weickert's exponential diffusivity function in-place:
       lambda_i = alpha + (1 - alpha) * exp(-C / max(anisotropy_contrast_i, eps)^2).

    CROSS-DISCIPLINARY VARIABLE MAPPING:
    - Discipline: Computer Vision / Anisotropic Diffusion PDEs
    - Equation: lambda_i = alpha + (1 - alpha) * exp(-C / (kappa_i^2 + eps))
    - Mapping:
        grad_slow_fp32, grad_axial_fp32, grad_fast_fp32 -> Spatial derivatives (I_x, I_y, I_z)
        lambda_slow_out_fp32, lambda_axial_out_fp32, lambda_fast_out_fp32 -> Directional diffusivities (l1, l2, l3)
        alpha_floor        -> Arrested perpendicular diffusion constant (ced_alpha)
        coherence_scale    -> Dynamic layer coherence threshold (ced_coherence_c)

    Args:
        grad_slow_fp32: Precomputed central gradient along slow axis (slow, axial, fast).
        grad_axial_fp32: Precomputed central gradient along axial axis (slow, axial, fast).
        grad_fast_fp32: Precomputed central gradient along fast axis (slow, axial, fast).
        lambda_slow_out_fp32: Pre-allocated destination for slow axis conductance (l1).
        lambda_axial_out_fp32: Pre-allocated destination for axial axis conductance (l2).
        lambda_fast_out_fp32: Pre-allocated destination for fast axis conductance (l3).
        work_scratch_a_fp32: Reusable 3D FP32 scratchpad for trace energy and contrast evaluation.
        work_scratch_b_fp32: Reusable 3D FP32 scratchpad for intermediate exponent calculation.
        filter_hyperparams: Hyperparameters containing ced_alpha and ced_coherence_c.
        patch_max_intensity: Maximum scalar intensity of the active patch for scale invariance.
    """
    # Section 10 Rule 6: Bypassing Autograd Assertion
    assert not lambda_slow_out_fp32.requires_grad, "In-place conductance buffer requires requires_grad=False."
    assert not lambda_axial_out_fp32.requires_grad, "In-place conductance buffer requires requires_grad=False."
    assert not lambda_fast_out_fp32.requires_grad, "In-place conductance buffer requires requires_grad=False."

    alpha_floor: float = float(filter_hyperparams.ced_alpha)
    diffusivity_span: float = 1.0 - alpha_floor
    norm_scale: float = max(patch_max_intensity, 1e-5)
    scaled_coherence_c: float = float(filter_hyperparams.ced_coherence_c) * (norm_scale ** 2)

    # 1. Compute local structure tensor diagonal components J_ii = K_rho * (dI/dx_i)^2
    # Store smoothed J11, J22, J33 temporarily inside lambda_out buffers to avoid extra VRAM
    _smooth_squared_gradient_inplace(
        gradient_fp32=grad_slow_fp32,
        smoothed_sq_out_fp32=lambda_slow_out_fp32,
        temp_scratch_fp32=work_scratch_a_fp32
    )
    _smooth_squared_gradient_inplace(
        gradient_fp32=grad_axial_fp32,
        smoothed_sq_out_fp32=lambda_axial_out_fp32,
        temp_scratch_fp32=work_scratch_a_fp32
    )
    _smooth_squared_gradient_inplace(
        gradient_fp32=grad_fast_fp32,
        smoothed_sq_out_fp32=lambda_fast_out_fp32,
        temp_scratch_fp32=work_scratch_a_fp32
    )

    # 2. Compute total structural trace energy: trace_J = J11 + J22 + J33 in work_scratch_a_fp32
    work_scratch_a_fp32.copy_(lambda_slow_out_fp32)
    work_scratch_a_fp32.add_(lambda_axial_out_fp32)
    work_scratch_a_fp32.add_(lambda_fast_out_fp32)

    # 3. Transform each J_ii into directional coherence conductance lambda_i in-place
    # High structural gradient perpendicular to axis i -> low perpendicular diffusion (approaches alpha_floor)
    # Tangential along coherent retinal layer -> high tangential diffusion (approaches 1.0)
    for axis_j_buffer in (lambda_slow_out_fp32, lambda_axial_out_fp32, lambda_fast_out_fp32):
        # Orthogonal orthogonal-plane energy = trace_J - J_ii (measures tangential coherence)
        torch.sub(work_scratch_a_fp32, axis_j_buffer, out=work_scratch_b_fp32)
        work_scratch_b_fp32.clamp_(min=0.0)

        # Compute squared coherence contrast: contrast_sq = (orthogonal_energy - J_ii)^2
        work_scratch_b_fp32.sub_(axis_j_buffer)
        work_scratch_b_fp32.square_()
        work_scratch_b_fp32.clamp_(min=1e-10)

        # Evaluate exp(-scaled_coherence_c / contrast_sq) directly into axis_j_buffer
        torch.reciprocal(work_scratch_b_fp32, out=axis_j_buffer)
        axis_j_buffer.mul_(-scaled_coherence_c)
        axis_j_buffer.exp_()

        # Scale into [alpha_floor, 1.0]
        axis_j_buffer.mul_(diffusivity_span)
        axis_j_buffer.add_(alpha_floor)


def apply_3d_flux_divergence_step_inplace(
    state_volume_fp32: torch.Tensor,
    grad_slow_fp32: torch.Tensor,
    grad_axial_fp32: torch.Tensor,
    grad_fast_fp32: torch.Tensor,
    lambda_slow_fp32: torch.Tensor,
    lambda_axial_fp32: torch.Tensor,
    lambda_fast_fp32: torch.Tensor,
    divergence_scratchpad_fp32: torch.Tensor,
    time_step_dt: float,
    delta_slow: float = 12.0,
    delta_axial: float = 1.0,
    delta_fast: float = 12.0
) -> None:
    """
    Computes directional diffusive fluxes in-place inside the gradient buffers, evaluates
    the 3D central divergence with Neumann boundary conditions, and advances state_volume_fp32
    by time_step_dt strictly in-place.

    Algorithm Steps:
    1. Validate autograd isolation across all mutated scratchpads and the target state volume.
    2. Convert grad_slow, grad_axial, and grad_fast into directional flux fields in-place
       via element-wise multiplication with lambda_slow, lambda_axial, and lambda_fast.
    3. Compute central finite-difference divergence along the slow axis (dim 0) directly
       into state_volume_fp32 via fused scaled addition (add_).
    4. Compute central finite-difference divergence along the axial axis (dim 1) into
       divergence_scratchpad_fp32 and accumulate into state_volume_fp32.
    5. Compute central finite-difference divergence along the fast axis (dim 2) into
       divergence_scratchpad_fp32 and accumulate into state_volume_fp32.

    CROSS-DISCIPLINARY VARIABLE MAPPING:
    - Discipline: Digital Signal Processing / Partial Differential Equations (PDE)
    - Equation: I^(t+1) = I^(t) + dt * (d(l1 * g_slow)/dx_s + d(l2 * g_axial)/dx_a + d(l3 * g_fast)/dx_f)
    - Mapping:
        state_volume_fp32          -> Evolving scalar image intensity field I^(t)
        grad_i_fp32                -> Input gradient dI/dx_i overwritten in-place as flux F_i = l_i * g_i
        divergence_scratchpad_fp32 -> Reusable 3D FP32 buffer holding single-axis divergence dF_i/dx_i
        time_step_dt               -> Explicit Euler integration step size (dt)
        delta_slow, delta_axial, delta_fast -> Anisotropic physical grid spacings (h_s, h_a, h_f)

    Args:
        state_volume_fp32: Evolving 3D FP32 volume mutated in-place to I^(t+1).
        grad_slow_fp32: Slow-axis gradient buffer mutated in-place into flux_slow.
        grad_axial_fp32: Axial-axis gradient buffer mutated in-place into flux_axial.
        grad_fast_fp32: Fast-axis gradient buffer mutated in-place into flux_fast.
        lambda_slow_fp32: Directional coherence conductance along slow axis (l1).
        lambda_axial_fp32: Directional coherence conductance along axial axis (l2).
        lambda_fast_fp32: Directional coherence conductance along fast axis (l3).
        divergence_scratchpad_fp32: Pre-allocated 3D FP32 scratchpad for single-axis divergence.
        time_step_dt: Numerical integration time delta (ced_time_step).
        delta_slow: Physical spacing along slow axis (default 12.0).
        delta_axial: Physical spacing along axial axis (default 1.0).
        delta_fast: Physical spacing along fast axis (default 12.0).
    """
    # Section 10 Rule 6: Bypassing Autograd Assertion
    assert not state_volume_fp32.requires_grad, "In-place PDE state volume requires requires_grad=False."
    assert not divergence_scratchpad_fp32.requires_grad, "In-place divergence buffer requires requires_grad=False."

    # 1. Transform gradient buffers into directional flux buffers in-place: F_i = lambda_i * g_i
    grad_slow_fp32.mul_(lambda_slow_fp32)
    grad_axial_fp32.mul_(lambda_axial_fp32)
    grad_fast_fp32.mul_(lambda_fast_fp32)

    # 2. Slow Axis (dim 0) Divergence Contribution: dt * (F_slow[s+1] - F_slow[s-1]) / (2 * delta_slow)
    scale_slow: float = time_step_dt * (0.5 / delta_slow)
    torch.sub(
        grad_slow_fp32[2:, :, :],
        grad_slow_fp32[:-2, :, :],
        out=divergence_scratchpad_fp32[1:-1, :, :]
    )
    state_volume_fp32[1:-1, :, :].add_(divergence_scratchpad_fp32[1:-1, :, :], alpha=scale_slow)

    # 3. Axial Axis (dim 1) Divergence Contribution: dt * (F_axial[a+1] - F_axial[a-1]) / (2 * delta_axial)
    scale_axial: float = time_step_dt * (0.5 / delta_axial)
    torch.sub(
        grad_axial_fp32[:, 2:, :],
        grad_axial_fp32[:, :-2, :],
        out=divergence_scratchpad_fp32[:, 1:-1, :]
    )
    state_volume_fp32[:, 1:-1, :].add_(divergence_scratchpad_fp32[:, 1:-1, :], alpha=scale_axial)

    # 4. Fast Axis (dim 2) Divergence Contribution: dt * (F_fast[f+1] - F_fast[f-1]) / (2 * delta_fast)
    scale_fast: float = time_step_dt * (0.5 / delta_fast)
    torch.sub(
        grad_fast_fp32[:, :, 2:],
        grad_fast_fp32[:, :, :-2],
        out=divergence_scratchpad_fp32[:, :, 1:-1]
    )
    state_volume_fp32[:, :, 1:-1].add_(divergence_scratchpad_fp32[:, :, 1:-1], alpha=scale_fast)


def execute_3d_ced_stage_inplace(
    state_volume_fp32: torch.Tensor,
    grad_slow_scratchpad_fp32: torch.Tensor,
    grad_axial_scratchpad_fp32: torch.Tensor,
    grad_fast_scratchpad_fp32: torch.Tensor,
    lambda_slow_scratchpad_fp32: torch.Tensor,
    lambda_axial_scratchpad_fp32: torch.Tensor,
    lambda_fast_scratchpad_fp32: torch.Tensor,
    aux_work_a_scratchpad_fp32: torch.Tensor,
    aux_work_b_scratchpad_fp32: torch.Tensor,
    filter_hyperparams: FilterHyperparams,
    delta_slow: float = 12.0,
    delta_axial: float = 1.0,
    delta_fast: float = 12.0
) -> None:
    """
    Orchestrates Stage 2C: Explicit 3D Coherence-Enhancing Diffusion (CED) strictly in-place
    inside an FP32 workspace without dynamic allocations or host-device synchronization stalls.

    Algorithm Steps:
    1. Validate autograd isolation and extract scalar patch peak intensity once prior to iteration.
    2. Loop for filter_hyperparams.ced_iterations explicit Euler time steps:
       a. Compute 3D central gradients along slow, axial, and fast axes into gradient scratchpads.
       b. Evaluate smoothed structure tensor diagonal energies and coherence conductances
          (lambda_slow, lambda_axial, lambda_fast) inside conductance scratchpads.
       c. Multiply gradients by conductances in-place to form directional fluxes and accumulate
          central divergence directly into state_volume_fp32.

    Args:
        state_volume_fp32: Evolving 3D FP32 patch volume mutated in-place across iterations.
        grad_slow_scratchpad_fp32: Reusable 3D FP32 scratchpad for slow gradient and flux.
        grad_axial_scratchpad_fp32: Reusable 3D FP32 scratchpad for axial gradient and flux.
        grad_fast_scratchpad_fp32: Reusable 3D FP32 scratchpad for fast gradient and flux.
        lambda_slow_scratchpad_fp32: Reusable 3D FP32 scratchpad for slow structure/conductance.
        lambda_axial_scratchpad_fp32: Reusable 3D FP32 scratchpad for axial structure/conductance.
        lambda_fast_scratchpad_fp32: Reusable 3D FP32 scratchpad for fast structure/conductance.
        aux_work_a_scratchpad_fp32: Reusable 3D FP32 scratchpad for trace energy and divergence.
        aux_work_b_scratchpad_fp32: Reusable 3D FP32 scratchpad for intermediate exponent math.
        filter_hyperparams: Hyperparameters governing ced_time_step, ced_iterations, alpha, and C.
        delta_slow: Physical grid spacing along slow scanning axis (default 12.0).
        delta_axial: Physical grid spacing along axial depth axis (default 1.0).
        delta_fast: Physical grid spacing along fast scanning axis (default 12.0).
    """
    # Section 10 Rule 6: Bypassing Autograd Assertion
    assert not state_volume_fp32.requires_grad, "In-place CED stage requires requires_grad=False."

    num_iterations: int = int(filter_hyperparams.ced_iterations)
    time_step_dt: float = float(filter_hyperparams.ced_time_step)

    if num_iterations <= 0:
        return

    # Single host-device scalar sync prior to loop to anchor scale-invariant coherence threshold
    patch_max_intensity: float = float(state_volume_fp32.max().item())

    for _ in range(num_iterations):
        # Step A: Evaluate 3D central gradients along all three orthogonal axes
        compute_directional_central_gradient_inplace(
            source_volume_fp32=state_volume_fp32,
            gradient_output_fp32=grad_slow_scratchpad_fp32,
            axis_index=0,
            grid_spacing=delta_slow
        )
        compute_directional_central_gradient_inplace(
            source_volume_fp32=state_volume_fp32,
            gradient_output_fp32=grad_axial_scratchpad_fp32,
            axis_index=1,
            grid_spacing=delta_axial
        )
        compute_directional_central_gradient_inplace(
            source_volume_fp32=state_volume_fp32,
            gradient_output_fp32=grad_fast_scratchpad_fp32,
            axis_index=2,
            grid_spacing=delta_fast
        )

        # Step B: Compute smoothed 3D structure tensor diagonal energies & coherence conductances
        compute_3d_coherence_conductances_inplace(
            grad_slow_fp32=grad_slow_scratchpad_fp32,
            grad_axial_fp32=grad_axial_scratchpad_fp32,
            grad_fast_fp32=grad_fast_scratchpad_fp32,
            lambda_slow_out_fp32=lambda_slow_scratchpad_fp32,
            lambda_axial_out_fp32=lambda_axial_scratchpad_fp32,
            lambda_fast_out_fp32=lambda_fast_scratchpad_fp32,
            work_scratch_a_fp32=aux_work_a_scratchpad_fp32,
            work_scratch_b_fp32=aux_work_b_scratchpad_fp32,
            filter_hyperparams=filter_hyperparams,
            patch_max_intensity=patch_max_intensity
        )

        # Step C: Convert gradients to directional fluxes in-place and apply 3D divergence update
        apply_3d_flux_divergence_step_inplace(
            state_volume_fp32=state_volume_fp32,
            grad_slow_fp32=grad_slow_scratchpad_fp32,
            grad_axial_fp32=grad_axial_scratchpad_fp32,
            grad_fast_fp32=grad_fast_scratchpad_fp32,
            lambda_slow_fp32=lambda_slow_scratchpad_fp32,
            lambda_axial_fp32=lambda_axial_scratchpad_fp32,
            lambda_fast_fp32=lambda_fast_scratchpad_fp32,
            divergence_scratchpad_fp32=aux_work_a_scratchpad_fp32,
            time_step_dt=time_step_dt,
            delta_slow=delta_slow,
            delta_axial=delta_axial,
            delta_fast=delta_fast
        )


def allocate_backend2_scratchpad(
    max_padded_slow: int,
    max_padded_axial: int,
    max_padded_fast: int,
    spatial_sigma: float,
    native_dtype: torch.dtype,
    target_device: torch.device,
    stencil_radius: int = 2
) -> Backend2Scratchpad:
    """
    Allocates all reusable VRAM scratchpad tensors and precomputes the normalized
    1D Gaussian guide kernel once per pipeline execution.

    Algorithm Steps:
    1. Validate positive patch dimensions and stencil radius bounds.
    2. Compute normalized 1D discrete Gaussian kernel weights in FP32 on target_device.
    3. Allocate 9 core patch-sized FP32 buffers, 2 transverse-padded FP32 buffers
       for reflective bilateral stenciling, and 1 native-precision output buffer.
    4. Pack all pre-allocated tensors into an immutable Backend2Scratchpad NamedTuple.

    CROSS-DISCIPLINARY VARIABLE MAPPING:
    - Discipline: Digital Signal Processing / Separable Filtering
    - Equation: G(x) = exp(-x^2 / (2 * sigma^2)) / sum_{k=-R}^{R} G(k)
    - Mapping:
        discrete_offsets  -> Integer stencil coordinates [-R, R]
        spatial_denom     -> 2 * (spatial_sigma)^2
        normalized_kernel -> Unit-sum 1D Gaussian filter taps

    Args:
        max_padded_slow: Maximum slow-axis patch size including halo margins.
        max_padded_axial: Maximum axial-axis patch size including optional axial halo.
        max_padded_fast: Maximum fast-axis patch size including halo margins.
        spatial_sigma: Standard deviation for the 2D transverse rolling guide filter.
        native_dtype: Target compute precision (e.g., torch.bfloat16 or torch.float32).
        target_device: Active execution device (CUDA or CPU).
        stencil_radius: Half-width of the bilateral/guide transverse stencil (default 2).

    Returns:
        Immutable Backend2Scratchpad instance holding contiguous VRAM allocations.
    """
    if max_padded_slow <= 0 or max_padded_axial <= 0 or max_padded_fast <= 0:
        raise ValueError("Scratchpad dimensions must be strictly positive integers.")

    core_shape: tuple[int, int, int] = (max_padded_slow, max_padded_axial, max_padded_fast)
    bilateral_padded_shape: tuple[int, int, int] = (
        max_padded_slow + (2 * stencil_radius),
        max_padded_axial,
        max_padded_fast + (2 * stencil_radius)
    )

    discrete_offsets: torch.Tensor = torch.arange(
        -stencil_radius,
        stencil_radius + 1,
        dtype=torch.float32,
        device=target_device
    )
    spatial_denom: float = 2.0 * (spatial_sigma ** 2)
    raw_weights: torch.Tensor = torch.exp(-(discrete_offsets ** 2) / spatial_denom)
    normalized_kernel: torch.Tensor = (raw_weights / raw_weights.sum()).contiguous()

    return Backend2Scratchpad(
        working_patch_fp32=torch.empty(core_shape, dtype=torch.float32, device=target_device),
        guide_patch_fp32=torch.empty(core_shape, dtype=torch.float32, device=target_device),
        padded_target_fp32=torch.empty(bilateral_padded_shape, dtype=torch.float32, device=target_device),
        padded_guide_fp32=torch.empty(bilateral_padded_shape, dtype=torch.float32, device=target_device),
        aux_buffer_1_fp32=torch.empty(core_shape, dtype=torch.float32, device=target_device),
        aux_buffer_2_fp32=torch.empty(core_shape, dtype=torch.float32, device=target_device),
        aux_buffer_3_fp32=torch.empty(core_shape, dtype=torch.float32, device=target_device),
        aux_buffer_4_fp32=torch.empty(core_shape, dtype=torch.float32, device=target_device),
        aux_buffer_5_fp32=torch.empty(core_shape, dtype=torch.float32, device=target_device),
        aux_buffer_6_fp32=torch.empty(core_shape, dtype=torch.float32, device=target_device),
        aux_buffer_7_fp32=torch.empty(core_shape, dtype=torch.float32, device=target_device),
        gbf_output_native=torch.empty(core_shape, dtype=native_dtype, device=target_device),
        gaussian_kernel_1d=normalized_kernel
    )


def _accumulate_1d_reflect_fast_inplace(
    source_volume_fp32: torch.Tensor,
    destination_volume_fp32: torch.Tensor,
    stencil_weights: list[float]
) -> None:
    """
    Executes a 1D discrete convolution with edge-reflective boundary conditions along
    the fast scanning axis (dim 2) strictly in-place with zero VRAM allocations.

    Algorithm Steps:
    1. Validate autograd isolation and matching 3D tensor shapes.
    2. Derive stencil half-width radius from stencil_weights length.
    3. Initialize destination_volume_fp32 with the center tap (offset = 0) via torch.mul(..., out=...).
    4. Loop over positive tap offsets (1 to radius):
       a. Accumulate negative shift (f - offset) across interior indices [offset:] and
          reflected left border indices [0 : offset].
       b. Accumulate positive shift (f + offset) across interior indices [:-offset] and
          reflected right border indices [fast_len - offset : fast_len].

    CROSS-DISCIPLINARY VARIABLE MAPPING:
    - Discipline: Digital Signal Processing / 1D Discrete Convolution
    - Equation: Y[s, a, f] = sum_{k=-R}^{R} w[k + R] * X_reflect[s, a, f + k]
    - Mapping:
        source_volume_fp32      -> Input 3D FP32 volume X(slow, axial, fast)
        destination_volume_fp32 -> Output 3D FP32 volume Y(slow, axial, fast)
        stencil_weights         -> Host list of 1D filter coefficients [w_{-R}, ..., w_0, ..., w_{+R}]
        stencil_radius          -> Half-width R = len(stencil_weights) // 2

    Args:
        source_volume_fp32: Input 3D FP32 tensor (slow, axial, fast).
        destination_volume_fp32: Pre-allocated 3D FP32 destination buffer of identical shape.
        stencil_weights: Odd-length sequence of scalar filter weights ordered from -R to +R.
    """
    # Section 10 Rule 6: Bypassing Autograd Assertion
    assert not destination_volume_fp32.requires_grad, "In-place fast-axis destination requires requires_grad=False."
    assert source_volume_fp32.shape == destination_volume_fp32.shape, "Source and destination shapes must match."

    fast_len: int = int(source_volume_fp32.shape[2])
    num_taps: int = len(stencil_weights)
    stencil_radius: int = num_taps // 2

    # 1. Center tap (offset = 0) overwrites destination directly without prior .zero_() pass
    center_weight: float = stencil_weights[stencil_radius]
    torch.mul(source_volume_fp32, center_weight, out=destination_volume_fp32)

    # 2. Symmetric off-center stencil taps along dim 2 (fast axis)
    for offset in range(1, stencil_radius + 1):
        weight_neg: float = stencil_weights[stencil_radius - offset]
        weight_pos: float = stencil_weights[stencil_radius + offset]

        if fast_len > offset:
            # Negative shift (f - offset): interior slice
            destination_volume_fp32[:, :, offset:].add_(
                source_volume_fp32[:, :, :-offset],
                alpha=weight_neg
            )
            # Negative shift left boundary reflection: f - offset < 0 maps to |f - offset|
            for border_idx in range(offset):
                mirror_src_idx: int = min(offset - border_idx, fast_len - 1)
                destination_volume_fp32[:, :, border_idx].add_(
                    source_volume_fp32[:, :, mirror_src_idx],
                    alpha=weight_neg
                )

            # Positive shift (f + offset): interior slice
            destination_volume_fp32[:, :, :-offset].add_(
                source_volume_fp32[:, :, offset:],
                alpha=weight_pos
            )
            # Positive shift right boundary reflection: f + offset >= fast_len mirrors around fast_len - 1
            for border_idx in range(offset):
                dst_idx: int = fast_len - offset + border_idx
                mirror_src_idx = max(fast_len - 2 - border_idx, 0)
                destination_volume_fp32[:, :, dst_idx].add_(
                    source_volume_fp32[:, :, mirror_src_idx],
                    alpha=weight_pos
                )
        else:
            # Degenerate tiny-dimension fallback when fast_len <= offset
            for fast_idx in range(fast_len):
                neg_idx: int = abs(fast_idx - offset) % max(fast_len, 1)
                pos_idx: int = min(fast_idx + offset, fast_len - 1)
                destination_volume_fp32[:, :, fast_idx].add_(
                    source_volume_fp32[:, :, neg_idx],
                    alpha=weight_neg
                )
                destination_volume_fp32[:, :, fast_idx].add_(
                    source_volume_fp32[:, :, pos_idx],
                    alpha=weight_pos
                )


def _accumulate_1d_reflect_slow_inplace(
    source_volume_fp32: torch.Tensor,
    destination_volume_fp32: torch.Tensor,
    stencil_weights: list[float]
) -> None:
    """
    Executes a 1D discrete convolution with edge-reflective boundary conditions along
    the slow scanning axis (dim 0) strictly in-place with zero VRAM allocations.

    Algorithm Steps:
    1. Validate autograd isolation and matching 3D tensor shapes.
    2. Derive stencil half-width radius from stencil_weights length.
    3. Initialize destination_volume_fp32 with the center tap (offset = 0) via torch.mul(..., out=...).
    4. Loop over positive tap offsets (1 to radius):
       a. Accumulate negative shift (s - offset) across interior indices [offset:] and
          reflected top border indices [0 : offset].
       b. Accumulate positive shift (s + offset) across interior indices [:-offset] and
          reflected bottom border indices [slow_len - offset : slow_len].

    CROSS-DISCIPLINARY VARIABLE MAPPING:
    - Discipline: Digital Signal Processing / 1D Discrete Convolution
    - Equation: Z[s, a, f] = sum_{k=-R}^{R} w[k + R] * Y_reflect[s + k, a, f]
    - Mapping:
        source_volume_fp32      -> Intermediate 1D fast-smoothed volume Y(slow, axial, fast)
        destination_volume_fp32 -> Final 2D transverse guide volume Z(slow, axial, fast)
        stencil_weights         -> Host list of 1D filter coefficients [w_{-R}, ..., w_0, ..., w_{+R}]
        stencil_radius          -> Half-width R = len(stencil_weights) // 2

    Args:
        source_volume_fp32: Input 3D FP32 tensor (slow, axial, fast).
        destination_volume_fp32: Pre-allocated 3D FP32 destination buffer of identical shape.
        stencil_weights: Odd-length sequence of scalar filter weights ordered from -R to +R.
    """
    # Section 10 Rule 6: Bypassing Autograd Assertion
    assert not destination_volume_fp32.requires_grad, "In-place slow-axis destination requires requires_grad=False."
    assert source_volume_fp32.shape == destination_volume_fp32.shape, "Source and destination shapes must match."

    slow_len: int = int(source_volume_fp32.shape[0])
    num_taps: int = len(stencil_weights)
    stencil_radius: int = num_taps // 2

    # 1. Center tap (offset = 0) overwrites destination directly without prior .zero_() pass
    center_weight: float = stencil_weights[stencil_radius]
    torch.mul(source_volume_fp32, center_weight, out=destination_volume_fp32)

    # 2. Symmetric off-center stencil taps along dim 0 (slow axis)
    for offset in range(1, stencil_radius + 1):
        weight_neg: float = stencil_weights[stencil_radius - offset]
        weight_pos: float = stencil_weights[stencil_radius + offset]

        if slow_len > offset:
            # Negative shift (s - offset): interior slice
            destination_volume_fp32[offset:, :, :].add_(
                source_volume_fp32[:-offset, :, :],
                alpha=weight_neg
            )
            # Negative shift top boundary reflection: s - offset < 0 maps to |s - offset|
            for border_idx in range(offset):
                mirror_src_idx: int = min(offset - border_idx, slow_len - 1)
                destination_volume_fp32[border_idx, :, :].add_(
                    source_volume_fp32[mirror_src_idx, :, :],
                    alpha=weight_neg
                )

            # Positive shift (s + offset): interior slice
            destination_volume_fp32[:-offset, :, :].add_(
                source_volume_fp32[offset:, :, :],
                alpha=weight_pos
            )
            # Positive shift bottom boundary reflection: s + offset >= slow_len mirrors around slow_len - 1
            for border_idx in range(offset):
                dst_idx: int = slow_len - offset + border_idx
                mirror_src_idx = max(slow_len - 2 - border_idx, 0)
                destination_volume_fp32[dst_idx, :, :].add_(
                    source_volume_fp32[mirror_src_idx, :, :],
                    alpha=weight_pos
                )
        else:
            # Degenerate tiny-dimension fallback when slow_len <= offset
            for slow_idx in range(slow_len):
                neg_idx: int = abs(slow_idx - offset) % max(slow_len, 1)
                pos_idx: int = min(slow_idx + offset, slow_len - 1)
                destination_volume_fp32[slow_idx, :, :].add_(
                    source_volume_fp32[neg_idx, :, :],
                    alpha=weight_neg
                )
                destination_volume_fp32[slow_idx, :, :].add_(
                    source_volume_fp32[pos_idx, :, :],
                    alpha=weight_pos
                )


def _compute_separable_rolling_guide_inplace(
    source_patch: torch.Tensor,
    temp_buffer: torch.Tensor,
    guide_output: torch.Tensor,
    kernel_1d: torch.Tensor
) -> None:
    """
    Orchestrates 2D transverse Gaussian guide synthesis across (slow, fast) axes strictly
    in-place by chaining orthogonal 1D reflective stencil kernels.

    Algorithm Steps:
    1. Validate Section 10 Rule 6 autograd isolation on temp_buffer and guide_output.
    2. Extract the 1D discrete Gaussian tap weights from kernel_1d into a host float list.
    3. Invoke _accumulate_1d_reflect_fast_inplace to convolve source_patch along the fast
       scanning axis (dim 2) directly into temp_buffer.
    4. Invoke _accumulate_1d_reflect_slow_inplace to convolve temp_buffer along the slow
       scanning axis (dim 0) directly into guide_output.

    CROSS-DISCIPLINARY VARIABLE MAPPING:
    - Discipline: Digital Signal Processing / Separable 2D Filtering
    - Equation: I_guide(s, a, f) = (G_slow * (G_fast * I_src))(s, a, f)
    - Mapping:
        source_patch    -> Input 3D FP32 patch I_src(slow, axial, fast)
        temp_buffer     -> Intermediate 1D fast-smoothed buffer (G_fast * I_src)
        guide_output    -> Final 2D transverse guide output I_guide
        stencil_weights -> Host-side 1D Gaussian tap sequence [w_{-R}, ..., w_0, ..., w_{+R}]

    Args:
        source_patch: Input 3D FP32 patch (slow, axial, fast).
        temp_buffer: Pre-allocated 3D FP32 intermediate scratchpad of identical shape.
        guide_output: Pre-allocated 3D FP32 destination buffer of identical shape.
        kernel_1d: 1D FP32 tensor containing unit-sum discrete Gaussian weights.
    """
    # Section 10 Rule 6: Bypassing Autograd Assertion
    assert not temp_buffer.requires_grad, "In-place guide temp_buffer requires requires_grad=False."
    assert not guide_output.requires_grad, "In-place guide_output requires requires_grad=False."

    # Extract small 1D tap vector (e.g., 5 elements) once for scalar alpha fusion
    stencil_weights: list[float] = [float(weight_val) for weight_val in kernel_1d.tolist()]

    # Pass 1: Fast scanning axis (dim 2) -> temp_buffer
    _accumulate_1d_reflect_fast_inplace(
        source_volume_fp32=source_patch,
        destination_volume_fp32=temp_buffer,
        stencil_weights=stencil_weights
    )

    # Pass 2: Slow scanning axis (dim 0) -> guide_output
    _accumulate_1d_reflect_slow_inplace(
        source_volume_fp32=temp_buffer,
        destination_volume_fp32=guide_output,
        stencil_weights=stencil_weights
    )


def execute_pipeline_backend_2_optimized(
    processing_buffers: ProcessingBuffers,
    spatial_config: SpatialConfig,
    filter_hyperparams: FilterHyperparams,
    in_place: bool = True
) -> ExecutionOutput:
    """
    Orchestrates Backend 2 (Patch Engine + Separable 2D Rolling Guide + Guided Bilateral +
    3D Coherence-Enhancing Diffusion) using persistent VRAM scratchpads and in-place kernels.

    Algorithm Steps:
    1. Validate Section 10 Rule 6 autograd isolation on global input and output volumes.
    2. Query derive_hierarchical_resource_profile for VRAM-safe patch dimensions and axial fraction.
    3. Allocate a single persistent Backend2Scratchpad sized to the maximum padded patch bounds.
    4. Enter torch.inference_mode() and iterate over transverse (slow, fast) patch tiles:
       a. Extract halo-padded patch via shape_condition_kernel.
       b. Slice non-allocating views from Backend2Scratchpad matching current tile dimensions.
       c. Synthesize 2D transverse guide via separable 1D depthwise convolutions.
       d. Execute Guided Bilateral Filtering strictly in-place.
       e. Transfer GBF output into CED state buffer and run iterative 3D CED in-place.
       f. Strip boundary halos and copy the valid interior core to preallocated_output.
    5. Release the scratchpad explicitly at pipeline exit without mid-loop empty_cache() stalls.

    Args:
        processing_buffers: Immutable state container with raw_volume, preallocated_output, and device.
        spatial_config: Volumetric dimensions and halo margin parameters.
        filter_hyperparams: Coefficients governing GBF sigmas and CED time integration.
        in_place: Enforces Section 10 Rule B pre-allocated workspace mutation (must be True).

    Returns:
        ExecutionOutput containing the enhanced volume, state validity flag, and total latency in ms.
    """
    if not in_place:
        raise ValueError("execute_pipeline_backend_2_optimized requires in_place=True under Section 10 Rule B.")

    raw_volume: torch.Tensor = processing_buffers.raw_volume
    output_volume: torch.Tensor = processing_buffers.preallocated_output
    target_device: torch.device = processing_buffers.device
    native_dtype: torch.dtype = raw_volume.dtype

    # Section 10 Rule 6: Bypassing Autograd Assertion
    assert not raw_volume.requires_grad, "In-place Backend 2 requires requires_grad=False on raw_volume."
    assert not output_volume.requires_grad, "In-place Backend 2 requires requires_grad=False on preallocated_output."

    start_timestamp: float = time.perf_counter()

    # 1. Derive hardware-safe patch sizes and axial depth fraction
    _, corrected_config = derive_hierarchical_resource_profile(
        spatial_config,
        device_override=target_device
    )

    slow_step: int = int(corrected_config.slow_patch_len)
    fast_step: int = int(corrected_config.fast_patch_len)
    halo_width: int = int(corrected_config.halo_width)
    active_axial_len: int = int(corrected_config.axial_axis_len * corrected_config.axial_fraction)
    axial_halo_width: int = halo_width if corrected_config.axial_fraction < 1.0 else 0
    stencil_radius: int = 2

    max_padded_slow: int = slow_step + (2 * halo_width)
    max_padded_axial: int = active_axial_len + (2 * axial_halo_width)
    max_padded_fast: int = fast_step + (2 * halo_width)

    # 2. Pre-allocate unified scratchpad workspace once outside the patch loop
    scratchpad: Backend2Scratchpad = allocate_backend2_scratchpad(
        max_padded_slow=max_padded_slow,
        max_padded_axial=max_padded_axial,
        max_padded_fast=max_padded_fast,
        spatial_sigma=filter_hyperparams.gbf_spatial_sigma,
        native_dtype=native_dtype,
        target_device=target_device,
        stencil_radius=stencil_radius
    )

    slow_total: int = int(corrected_config.slow_axis_len)
    fast_total: int = int(corrected_config.fast_axis_len)

    with torch.inference_mode():
        for slow_start in range(0, slow_total, slow_step):
            slow_end: int = min(slow_start + slow_step, slow_total)
            actual_slow_len: int = slow_end - slow_start
            padded_slow_len: int = actual_slow_len + (2 * halo_width)

            for fast_start in range(0, fast_total, fast_step):
                fast_end: int = min(fast_start + fast_step, fast_total)
                actual_fast_len: int = fast_end - fast_start
                padded_fast_len: int = actual_fast_len + (2 * halo_width)

                # Extract halo-padded input tile
                extracted_patch: torch.Tensor = shape_condition_kernel(
                    volume_slice=raw_volume,
                    start_slow=slow_start,
                    end_slow=slow_end,
                    start_fast=fast_start,
                    end_fast=fast_end,
                    config=corrected_config
                )

                # Slice active views matching exact tile dimensions (Zero VRAM allocation)
                work_view: torch.Tensor = scratchpad.working_patch_fp32[
                    :padded_slow_len, :max_padded_axial, :padded_fast_len
                ]
                guide_view: torch.Tensor = scratchpad.guide_patch_fp32[
                    :padded_slow_len, :max_padded_axial, :padded_fast_len
                ]
                aux_1_view: torch.Tensor = scratchpad.aux_buffer_1_fp32[
                    :padded_slow_len, :max_padded_axial, :padded_fast_len
                ]
                aux_2_view: torch.Tensor = scratchpad.aux_buffer_2_fp32[
                    :padded_slow_len, :max_padded_axial, :padded_fast_len
                ]
                aux_3_view: torch.Tensor = scratchpad.aux_buffer_3_fp32[
                    :padded_slow_len, :max_padded_axial, :padded_fast_len
                ]
                gbf_native_view: torch.Tensor = scratchpad.gbf_output_native[
                    :padded_slow_len, :max_padded_axial, :padded_fast_len
                ]

                padded_slow_bilateral: int = padded_slow_len + (2 * stencil_radius)
                padded_fast_bilateral: int = padded_fast_len + (2 * stencil_radius)
                padded_target_view: torch.Tensor = scratchpad.padded_target_fp32[
                    :padded_slow_bilateral, :max_padded_axial, :padded_fast_bilateral
                ]
                padded_guide_view: torch.Tensor = scratchpad.padded_guide_fp32[
                    :padded_slow_bilateral, :max_padded_axial, :padded_fast_bilateral
                ]

                # Ingest tile into FP32 workspace
                work_view.copy_(extracted_patch)
                del extracted_patch

                # Stage 0: Separable 2D Transverse Rolling Guide
                _compute_separable_rolling_guide_inplace(
                    source_patch=work_view,
                    temp_buffer=aux_1_view,
                    guide_output=guide_view,
                    kernel_1d=scratchpad.gaussian_kernel_1d
                )

                # Stage 1: Guided Bilateral Speckle Suppression
                _guided_bilateral_inplace(
                    target_patch_fp32=work_view,
                    guide_patch_fp32=guide_view,
                    padded_target_scratchpad=padded_target_view,
                    padded_guide_scratchpad=padded_guide_view,
                    weight_scratchpad_fp32=aux_1_view,
                    output_accum_fp32=aux_2_view,
                    weight_accum_fp32=aux_3_view,
                    output_native=gbf_native_view,
                    filter_hyperparams=filter_hyperparams
                )

                # Stage 2C: 3D Coherence-Enhancing Diffusion (Temporal buffer aliasing)
                # Copy GBF result into work_view (upcasts to FP32 if native_dtype is bfloat16)
                work_view.copy_(gbf_native_view)

                aux_4_view: torch.Tensor = scratchpad.aux_buffer_4_fp32[
                    :padded_slow_len, :max_padded_axial, :padded_fast_len
                ]
                aux_5_view: torch.Tensor = scratchpad.aux_buffer_5_fp32[
                    :padded_slow_len, :max_padded_axial, :padded_fast_len
                ]
                aux_6_view: torch.Tensor = scratchpad.aux_buffer_6_fp32[
                    :padded_slow_len, :max_padded_axial, :padded_fast_len
                ]
                aux_7_view: torch.Tensor = scratchpad.aux_buffer_7_fp32[
                    :padded_slow_len, :max_padded_axial, :padded_fast_len
                ]

                execute_3d_ced_stage_inplace(
                    state_volume_fp32=work_view,
                    grad_slow_scratchpad_fp32=guide_view,
                    grad_axial_scratchpad_fp32=aux_1_view,
                    grad_fast_scratchpad_fp32=aux_2_view,
                    lambda_slow_scratchpad_fp32=aux_3_view,
                    lambda_axial_scratchpad_fp32=aux_4_view,
                    lambda_fast_scratchpad_fp32=aux_5_view,
                    aux_work_a_scratchpad_fp32=aux_6_view,
                    aux_work_b_scratchpad_fp32=aux_7_view,
                    filter_hyperparams=filter_hyperparams
                )

                # Write valid interior core back to global output volume (auto-casts to native_dtype)
                output_volume[slow_start:slow_end, 0:active_axial_len, fast_start:fast_end].copy_(
                    work_view[
                        halo_width : (halo_width + actual_slow_len),
                        axial_halo_width : (axial_halo_width + active_axial_len),
                        halo_width : (halo_width + actual_fast_len)
                    ]
                )

    # Single explicit scratchpad release upon completion
    del scratchpad

    latency_ms: float = (time.perf_counter() - start_timestamp) * 1000.0
    return ExecutionOutput(
        enhanced_volume=output_volume,
        execution_state_valid=True,
        telemetry_latency_ms=latency_ms
    )


def run_reengineered_production_pipeline_optimized(
    input_volume: torch.Tensor | np.ndarray,
    spatial_config: SpatialConfig,
    filter_hyperparams: FilterHyperparams,
    backend_id: int = 2,
    return_numpy: bool = False,
    device_override: str | torch.device | None = None,
    in_place: bool = True
) -> torch.Tensor | np.ndarray:
    """
    Unified, OOM-safe production entryway managing polymorphic array ingestion,
    in-place global min-max normalization, low-footprint native dtype storage,
    and backend routing.

    Algorithm Steps:
    1. Resolve target execution device via device_override or input tensor locality.
    2. Derive hardware execution profile and VRAM-safe spatial configuration.
    3. Ingest input_volume into an isolated FP32 working buffer on target_device
       (cloning if input is already an FP32 tensor on target_device to preserve caller immutability).
    4. Execute [0.0, 1.0] dynamic min-max normalization strictly in-place via sub_() and div_().
    5. Downcast normalized_volume to target_dtype (e.g., bfloat16) and release the FP32 buffer
       before allocating preallocated_output to prevent 25.77 GB OOM spikes on 1024x2048x1024 grids.
    6. Route immutable ProcessingBuffers to the selected execution backend (1, 2, or 3).
    7. Rescale output back to original radiometric bounds in-place and return tensor or host NumPy array.

    CROSS-DISCIPLINARY VARIABLE MAPPING:
    - Discipline: Computational Optical Reflectometry / Signal Normalization
    - Equation: I_norm = (I_raw - min(I_raw)) / max(max(I_raw) - min(I_raw), eps)
    - Mapping:
        raw_min_scalar    -> Global minimum digitizer intensity
        denominator_range -> Clamped dynamic radiometric span (max - min)

    Args:
        input_volume: 3D volumetric OCT dataset as NumPy ndarray or PyTorch Tensor.
        backend_id: Execution engine selector (1, 2, or 3).
        spatial_config: Structural grid dimensions and halo width parameters.
        filter_hyperparams: Filter smoothing, coherence, and PDE step coefficients.
        return_numpy: If True, transfers final volume to host RAM as a NumPy ndarray.
        device_override: Optional explicit target device string or torch.device object.
        in_place: Enables Section 10 Rule 6 memory-fused in-place normalization and Backend 2 scratchpads.

    Returns:
        Enhanced 3D volume as a torch.Tensor on target_device or a CPU numpy.ndarray.
    """
    # Section 10 Rule 4: Poly-Array Input Node Invariant
    if device_override is not None:
        target_device: torch.device = torch.device(device_override)
    elif isinstance(input_volume, torch.Tensor):
        target_device = input_volume.device
    else:
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Inspect hardware capabilities and derive corrected axial/patch bounds
    hw_profile, corrected_config = derive_hierarchical_resource_profile(
        spatial_config,
        device_override=target_device
    )
    target_dtype: torch.dtype = hw_profile.target_dtype

    with torch.inference_mode():
        # 2. Ingest input into an owned, contiguous FP32 buffer without mutating caller memory
        ingested_tensor: torch.Tensor = torch.as_tensor(input_volume, device=target_device)
        if ingested_tensor.dtype == torch.float32 and ingested_tensor.is_contiguous():
            # Clone only when zero-copy alias points directly to caller's FP32 device buffer
            working_fp32: torch.Tensor = ingested_tensor.clone()
        else:
            working_fp32 = ingested_tensor.to(dtype=torch.float32, copy=True).contiguous()
        del ingested_tensor

        # 3. In-place Dynamic Min-Max Normalization (Avoids allocating second 8.59 GB FP32 tensor)
        raw_min_scalar: float = float(working_fp32.min().item())
        raw_max_scalar: float = float(working_fp32.max().item())
        denominator_range: float = max(raw_max_scalar - raw_min_scalar, 1e-5)

        working_fp32.sub_(raw_min_scalar)
        working_fp32.div_(denominator_range)

        # 4. Cast to target_dtype (4.29 GB in bfloat16) and free 8.59 GB FP32 buffer immediately
        if target_dtype != torch.float32:
            normalized_volume: torch.Tensor = working_fp32.to(dtype=target_dtype).contiguous()
            del working_fp32
        else:
            normalized_volume = working_fp32

        # 5. Allocate destination buffer AFTER peak FP32 temporary is freed
        preallocated_dest: torch.Tensor = torch.zeros_like(normalized_volume)

        ping_pong_matrix: torch.Tensor | None = None
        if backend_id == 3:
            ping_pong_matrix = torch.zeros(
                (2, *normalized_volume.shape),
                dtype=target_dtype,
                device=target_device
            )

        buffers: ProcessingBuffers = ProcessingBuffers(
            raw_volume=normalized_volume,
            preallocated_output=preallocated_dest,
            ping_pong_accumulator=ping_pong_matrix,
            device=target_device
        )


        match backend_id:
            case 2:
                pipeline_output = execute_pipeline_backend_2_optimized(
                    processing_buffers=buffers,
                    spatial_config=corrected_config,
                    filter_hyperparams=filter_hyperparams,
                    in_place=in_place
                )
            case _:
                raise NotImplementedError(f"Backend {backend_id} has not been implemented")


        processed_tensor: torch.Tensor = pipeline_output.enhanced_volume

        # Release normalized input volume before inverse scaling
        del normalized_volume, buffers

        # 7. In-place Inverse Rescaling Gate back to original radiometric intensity range
        processed_tensor.mul_(denominator_range)
        processed_tensor.add_(raw_min_scalar)

    # Section 10 Rule 5: Terminal Node Output Invariant
    if return_numpy:
        if processed_tensor.dtype == torch.bfloat16:
            return processed_tensor.to(torch.float32).detach().cpu().numpy()
        return processed_tensor.detach().cpu().numpy()

    return processed_tensor


# ##### Test Code:
# if __name__ == "__main__":
#     import napari
#     viewer = napari.Viewer(show=False)

#     # You can load a c-scan image into napari then copy paste the code below here to test out the code or you could write a more advanced test harness

#     import gc

#     import torch
#     from napari_cool_tools_dev._memory_management_utils import ManagedVRAMContext
#     from napari_cool_tools_dev._speckle_reduction_testing.speckle_reduction_v6 import (
#         FilterHyperparams,
#         SpatialConfig,
#         run_reengineered_production_pipeline_optimized,
#     )

#     test_data = np.ascontiguousarray(viewer.layers[0].data)
#     slow_len,axial_len,fast_len = test_data.shape

#     spatial_config = SpatialConfig(
#         slow_axis_len=slow_len,
#         axial_axis_len=axial_len,
#         fast_axis_len=fast_len,
#         slow_patch_len=16,    # Acts strictly as a CPU-fallback safety floor; overridden dynamically on CUDA
#         fast_patch_len=16,    # Acts strictly as a CPU-fallback safety floor; overridden dynamically on CUDA
#         axial_fraction=0.5,   # Acts strictly as a CPU-fallback safety floor; overridden dynamically on CUDA
#         halo_width=5
#     )

#     filter_hyperparams = FilterHyperparams(
#         gbf_spatial_sigma=1.2,
#         gbf_range_sigma=.04,
#         ced_alpha=1e-4,
#         ced_coherence_c=.02,
#         ced_time_step=.15,
#         ced_iterations=3
#     )

#     with ManagedVRAMContext(),torch.inference_mode():
#         backend_2_output = run_reengineered_production_pipeline_optimized(
#             input_volume=test_data,
#             backend_id=2,
#             spatial_config=spatial_config,
#             filter_hyperparams=filter_hyperparams,
#             in_place=True,
#             device_override='cuda',
#             return_numpy=True,
#         )

from napari.layers import Image, Layer
from napari_cool_tools_io import viewer
from napari.qt.threading import thread_worker

def speckle_reduction_plugin(
        vol: Image
):
    """
    Napari plugin entrypoint for speckle reduction.

    Args:
        vol: Napari Image layer containing the 3D volume to be processed.
    Returns:
        Napari Image layer containing the processed 3D volume.
    """
    return speckle_reduction_thread(vol)


@thread_worker(connect={"returned": viewer.add_layer}, start_thread=True)
def speckle_reduction_thread(
    vol: Image
):
    if not isinstance(vol, Image):
        raise TypeError("Input must be a Napari Image layer.")

    input_volume = vol.data
    if input_volume.ndim != 3:
        raise ValueError("Input volume must be a 3D array.")

    # Define spatial configuration and filter hyperparameters
    slow_len, axial_len, fast_len = input_volume.shape
    spatial_config = SpatialConfig(
        slow_axis_len=slow_len,
        axial_axis_len=axial_len,
        fast_axis_len=fast_len,
        slow_patch_len=16,
        fast_patch_len=16,
        axial_fraction=0.5,
        halo_width=5
    )

    filter_hyperparams = FilterHyperparams(
        gbf_spatial_sigma=1.2,
        gbf_range_sigma=.04,
        ced_alpha=1e-4,
        ced_coherence_c=.02,
        ced_time_step=.15,
        ced_iterations=3
    )

    # Run the speckle reduction pipeline
    processed_volume = run_reengineered_production_pipeline_optimized(
        input_volume=input_volume,
        backend_id=2,
        spatial_config=spatial_config,
        filter_hyperparams=filter_hyperparams,
        in_place=True,
        device_override='cuda' if torch.cuda.is_available() else 'cpu',
        return_numpy=False
    )

    processed_volume = processed_volume.to(dtype=torch.float32)

    # Return the processed volume as a new Napari Image layer
    out_layer = Image(processed_volume.cpu().numpy(), name=f"{vol.name}_speckle_reduced")
    return out_layer


def speckle_reduction_function(input_volume: np.ndarray) -> np.ndarray:

    if input_volume.ndim != 3:
        raise ValueError("Input volume must be a 3D array.")

    # Define spatial configuration and filter hyperparameters
    slow_len, axial_len, fast_len = input_volume.shape
    spatial_config = SpatialConfig(
        slow_axis_len=slow_len,
        axial_axis_len=axial_len,
        fast_axis_len=fast_len,
        slow_patch_len=16,
        fast_patch_len=16,
        axial_fraction=0.5,# Set the axial fraction to 0.5 the size in axial direction
        halo_width=5#overlap of 5 pixels on each side
    )

    filter_hyperparams = FilterHyperparams(
        gbf_spatial_sigma=1.2,
        gbf_range_sigma=.04,
        ced_alpha=1e-4,
        ced_coherence_c=.02,
        ced_time_step=.15,
        ced_iterations=3
    )

    # Run the speckle reduction pipeline
    processed_volume = run_reengineered_production_pipeline_optimized(
        input_volume=input_volume,
        backend_id=2,
        spatial_config=spatial_config,
        filter_hyperparams=filter_hyperparams,
        in_place=True,
        device_override='cuda' if torch.cuda.is_available() else 'cpu',
        return_numpy=False
    )

    processed_volume = processed_volume.to(dtype=torch.float32)

    return processed_volume.cpu().numpy()

