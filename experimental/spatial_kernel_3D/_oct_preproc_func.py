import gc
import math
from typing import Final

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.functional as torch_functional
from cool_tools_batch._img_proc._equlization_funcs_utils import (
    OCTHistogramLandmarks,
    plot_histogram_knee_unified,
)
from napari.layers import Image
from napari.utils.notifications import show_error
from napari_cool_tools_img_proc._normalization_funcs import normalize_data_in_range_func

from napari_cool_tools_oct_preproc import Operation


def auto_contrast(
    img: Image,
    lower_percentile: float = .5,
    upper_percentile: float = 99.5,
    num_averages: int = 1,
):
    vol = img.data
    n = num_averages

    if n == 0:
        n = 1
    
    if vol.ndim == 3:
        center = vol.shape[0] // 2

        half = n // 2
        if n % 2 == 1:  # odd
            temp_frame = vol[center-half : center+half+1]
        else:           # even
            temp_frame = vol[center-half : center+half]

        temp_frame = np.mean(temp_frame, axis=0)
        vmin, vmax = np.percentile(temp_frame, (lower_percentile, upper_percentile))
        img.contrast_limits = (float(vmin), float(vmax))

    elif vol.ndim == 2:
        vmin, vmax = np.percentile(vol, (lower_percentile, upper_percentile))
        img.contrast_limits = (float(vmin), float(vmax))
    else:
        show_error("Input image must be 2D or 3D.")
        return


def desine(frame: torch.Tensor, mode = "bilinear", align_corners: bool = False, transpose: bool = True, scale_fac: int = 2) -> torch.Tensor:
    def desine_torch_2D(frame: torch.Tensor, mode = "bilinear", align_corners: bool = False, transpose: bool = True) -> torch.Tensor:
        """
        Regrid a 2D array from sine-spaced samples to uniform (linspace) along the chosen axis.
        Uses F.grid_sample with an analytically derived inverse mapping.
        
        Args:
            frame: 2D tensor [H, W], sine-sampled along axis (0 or 1).
            axis:  0 -> rows are sine-sampled; 1 -> columns are sine-sampled.
            device: 'cpu' or 'cuda'
        Returns:
            2D tensor [H, W] on the same device as requested.
        """
        # If sine sampling is along columns, we work with [H, W].
        # If along rows, transpose to treat rows as columns, then transpose back.
        x = frame
        if transpose:
            x = x.t()  # work on columns

        H, W = x.shape  # now sine-sampling is along the last dimension (width)

        # Prepare input for grid_sample: [N=1, C=1, H, W]
        x = x.unsqueeze(0).unsqueeze(0)

        # --- Build inverse mapping from uniform output index j -> sine-sampled source index n_src ---
        # grid_sample with align_corners=True interprets indices in [0..W-1] mapped to [-1..1] by:  g = 2*i/(W-1)-1
        Wm1 = float(W - 1)
        j = torch.linspace(0.0, Wm1, W, device=frame.device)                  # uniform target coords
        # inverse of: y_org = (Wm1/2) * sin(theta) + (Wm1/2), with theta = (pi/Wm1)*n - pi/2
        # Solve for n given y=j:
        arg = (j - Wm1 * 0.5) / (Wm1 * 0.5)                             # in [-1, 1]
        arg = torch.clamp(arg, -1.0, 1.0)                               # numeric safety
        theta = torch.arcsin(arg)                                       # [-pi/2, pi/2]
        n_src = (theta + math.pi * 0.5) * (Wm1 / math.pi)               # source index in [0..W-1]
        grid_x = (2.0 * n_src / Wm1) - 1.0                              # normalize to [-1, 1]

        # Tile across rows; y stays linear (identity)
        grid_x = grid_x.unsqueeze(0).repeat(H, 1)                       # [H, W]
        grid_y = torch.linspace(-1.0, 1.0, H, device=frame.device).unsqueeze(1).repeat(1, W)  # [H, W]
        grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)       # [1, H, W, 2]

        # Sample (bilinear = linear along each axis; zeros outside)
        y = F.grid_sample(
            x, grid, mode=mode, padding_mode="zeros", align_corners=align_corners
        ).squeeze(0).squeeze(0)  # [H, W]

        if transpose:
            y = y.t()

        return y

    def desine_torch_3d(frame: torch.Tensor, mode = "bilinear", align_corners: bool = False, transpose: bool = True, scale_fac: int = 1) -> torch.Tensor:
        """
        Regrid a 3D volume from sine-spaced samples to uniform (linspace)
        along the chosen axis (0, 1, or 2).
        Uses F.grid_sample for trilinear interpolation.

        Args:
            frame: 3D tensor [D, H, W] (float32 or float64)
            axis:  which dimension is sine-sampled (0=depth, 1=height, 2=width)
            device: 'cpu' or 'cuda'
        Returns:
            3D tensor [D, H, W] after resampling to uniform spacing.
        """
        # move to float32 for F.grid_sample
        interp_mode = "bilinear"
        if mode == "nearest":
            interp_mode = "nearest-exact"
        else:
            interp_mode = mode

        print(f"Grid smaple mode: {mode} with interpolation mode: {interp_mode}")
                    # permute so sine-axis becomes last (W)
        if transpose:
            frame = frame.permute(0, 2, 1)  # H,W,D [800,800,1024] -> [800,1024,800]

        y = torch.zeros_like(frame)

        _,H, W = y.shape  # now W is sine-sampled axis
        W = W * scale_fac

        # --- Build inverse mapping from uniform output index j -> sine-sampled source index n_src ---
        # grid_sample with align_corners=True interprets indices in [0..W-1] mapped to [-1..1] by:  g = 2*i/(W-1)-1
        Wm1 = float(W - 1)
        j = torch.linspace(0.0, Wm1, W, device=frame.device)                  # uniform target coords
        # inverse of: y_org = (Wm1/2) * sin(theta) + (Wm1/2), with theta = (pi/Wm1)*n - pi/2
        # Solve for n given y=j:
        arg = (j - Wm1 * 0.5) / (Wm1 * 0.5)                             # in [-1, 1]
        arg = torch.clamp(arg, -1.0, 1.0)                               # numeric safety
        theta = torch.arcsin(arg)                                       # [-pi/2, pi/2]
        n_src = (theta + math.pi * 0.5) * (Wm1 / math.pi)               # source index in [0..W-1]
        grid_x = (2.0 * n_src / Wm1) - 1.0                              # normalize to [-1, 1]

        # Tile across rows; y stays linear (identity)
        grid_x = grid_x.unsqueeze(0).repeat(H, 1)                       # [H, W]
        grid_y = torch.linspace(-1.0, 1.0, H, device=frame.device).unsqueeze(1).repeat(1, W)  # [H, W]
        grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)       # [1, H, W, 2]

        for i, x in enumerate(frame):

            # add batch/channel dims: [N,C,H,W]
            x = x.unsqueeze(0).unsqueeze(0)

            #up sample image
            if interp_mode not in ("area","nearest","nearest-exact"):
                x = torch.nn.functional.interpolate(
                    x,
                    scale_factor=(1.0, scale_fac),  # explicit output size
                    mode=interp_mode,
                    # mode='bilinear',
                    align_corners=False
                )
            else:
                x = torch.nn.functional.interpolate(
                    x,
                    scale_factor=(1.0, scale_fac),  # explicit output size
                    mode=interp_mode,
                    # mode='bilinear',
                )

            # Sample (bilinear = linear along each axis; zeros outside)
            x = F.grid_sample(
                x, grid, mode=mode, padding_mode="zeros", align_corners=align_corners
            )

            #down sample image
            if interp_mode not in ("area","nearest","nearest-exact"):
                x = torch.nn.functional.interpolate(
                    x,
                    scale_factor=(1.0, 1.0/scale_fac),  # explicit output size
                    mode=interp_mode,
                    # mode='bilinear',
                    align_corners=False
                )
            else:
                    x = torch.nn.functional.interpolate(
                    x,
                    scale_factor=(1.0, 1.0/scale_fac),  # explicit output size
                    mode=interp_mode,
                    # mode='bilinear',
                )

            y[i] = x.squeeze(0).squeeze(0)  # [D,H,W]


        # undo permutation
        if transpose:
            y = y.permute(0, 2, 1)  # back to [D,H,W]

        return y

    if frame.dim() == 2:
        return desine_torch_2D(frame, mode=mode, align_corners=align_corners, transpose=transpose)
    elif frame.dim() == 3:
        return desine_torch_3d(frame, mode=mode, align_corners=align_corners,transpose=transpose, scale_fac=scale_fac)

from napari_cool_tools_io import device
from napari_cool_tools_oct_preproc import OCTACalc 
import numpy as np

def generate_octa(
    img: np.ndarray,
    mscans: int = 1,
    calc: OCTACalc = OCTACalc.STD,
    ) -> np.ndarray:

    """Generate OCTA volume from structural OCT data."""
    """All operation are done using torch for speed."""
    """but the output is in numpy format for napari compatibility."""

    m_img = torch.tensor(img).to(device)

    new_shape = (-1, mscans, img.shape[-2], img.shape[-1])
    m_img = m_img.reshape(new_shape)
    
    if calc == OCTACalc.STD:
        out_data = m_img.std(dim=1)

    elif calc == OCTACalc.VAR:
        out_data = m_img.var(dim=1)

    elif calc == OCTACalc.VAR2:
        out_data = m_img.var(dim=1)
        out_data = out_data**2

    elif calc == OCTACalc.ADA :
        #amplitude decorrelation        
        out_data = torch.zeros((m_img.shape[0],m_img.shape[-2],m_img.shape[-1]), device=device)
        for idx,pair in enumerate(m_img):
            for ii in range(0,mscans-1):
                frameA = pair[ii]
                frameB = pair[ii+1]

                ada = 1 - (frameA * frameB) / (0.5*frameA**2 + 0.5*frameB**2)
                out_data[idx] = out_data[idx]+ada

            #average ada
            out_data[idx] = out_data[idx]/(mscans-1)

    elif calc == OCTACalc.ADAVAR2 :
        out_data = torch.zeros((m_img.shape[0],m_img.shape[-2],m_img.shape[-1]), device=device)
        for idx,pair in enumerate(m_img):
            for ii in range(0,mscans-1):
                frameA = pair[ii]
                frameB = pair[ii+1]

                ada = 1 - (frameA * frameB) / (0.5*frameA**2 + 0.5*frameB**2)
                out_data[idx] = out_data[idx]+ada

            #average ada
            out_data[idx] = out_data[idx]/(mscans-1)
            out_data[idx] = out_data[idx] * (m_img[idx].var(dim=0)**2)

    out_data_numpy = out_data.cpu().numpy()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return out_data_numpy


def reclaim_system_memory() -> None:
    """
    Performs strict memory reclamation for high-volume GPU processing.
    
    Explicitly triggers Python garbage collection sweeps and clears backend-specific
    device caches to guarantee unreferenced memory blocks are unmapped.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def calculate_axial_chunk_size(
    slow_dimension: int, 
    fast_dimension: int, 
    safety_factor: float = 0.5,
    device: torch.device | None = None
) -> int:
    """
    Calculates the maximum stable axial slices per batch based on available VRAM.

    Ensures the memory allocation footprint remains static throughout execution
    to prevent mid-loop allocations from causing unpredictable runtime crashes.

    Parameters:
        slow_dimension (int): Count of B-scans in the volume (S).
        fast_dimension (int): Count of A-scans per B-scan (F).
        safety_factor (float): Fraction of free VRAM safely available for consumption.
        device (Optional[torch.device]): Target hardware context being queried.

    Returns:
        int: Total count of axial slices (Z-layers) permitted inside a single streaming slice.
    """
    if device is not None and device.type != "cuda":
        return 32
    if device is None and not torch.cuda.is_available():
        return 32
    
    try:
        # Use target device if explicitly passed, otherwise fall back to active default context
        target_device: Final[torch.device] = device if device is not None else torch.device("cuda:0")
        free_memory_bytes, _ = torch.cuda.mem_get_info(target_device)
        
        # Voxel allocation: float32 (4 bytes).
        # Factor 6.0 bounds streaming inputs, reflection padding limits, and temporary convolution maps.
        bytes_per_axial_layer: Final[float] = slow_dimension * fast_dimension * 4 * 6.0 
        recommended_chunk: Final[int] = int((free_memory_bytes * safety_factor) // bytes_per_axial_layer)
        return max(4, recommended_chunk)
    except Exception:
        return 16

def apply_spatial_axial_averaging(
    volume: np.ndarray | torch.Tensor,
    slow_window: int = 3,
    fast_window: int = 3,
    axial_window: int = 3,
    sigma_slow: float = 0.6,
    sigma_fast: float = 0.6,
    sigma_axial: float = 0.6,
    enable_axial_filter: bool = True,
    device_override: str | torch.device | None = None,
    return_as_numpy: bool | None = None
) -> np.ndarray | torch.Tensor:
    """
    Executes raw linear-domain spatial/axial filtration on massive unscaled OCT volumes.

    Polymorphic interface that accepts both NumPy ndarrays and PyTorch tensors. Resolves 
    execution hardware contexts automatically or processes data via explicit overrides.

    Parameters:
        volume (np.ndarray | torch.Tensor): Input 3D structural data [Slow, Axial, Fast].
        slow_window, fast_window, axial_window (int): Convolution kernel diameters.
        sigma_slow, sigma_fast, sigma_axial (float): Gaussian distributions footprints.
        enable_axial_filter (bool): Toggles sequential depth filtering passes.
        device_override (Optional[str | torch.device]): Target compute context hardware layout.
        return_as_numpy (Optional[bool]): Controls format resolution. If None, matches input type.

    Returns:
        np.ndarray | torch.Tensor: The smoothed data volume structured to requested specifications.
    """
    is_numpy_input: Final[bool] = isinstance(volume, np.ndarray)
    resolve_to_numpy: Final[bool] = is_numpy_input if return_as_numpy is None else return_as_numpy

    temp_tensor: Final[torch.Tensor] = torch.as_tensor(volume)
    
    if device_override is not None:
        target_device: Final[torch.device] = torch.device(device_override)
    else:
        if temp_tensor.is_cuda:
            target_device = temp_tensor.device
        else:
            target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    working_volume: Final[torch.Tensor] = temp_tensor.to(device=target_device, dtype=torch.float32)
    slow_count, axial_count, fast_count = working_volume.shape

    axial_chunk_size: Final[int] = calculate_axial_chunk_size(
        slow_count, fast_count, safety_factor=0.5, device=target_device
    )
    
    slow_coords = torch.arange(-(slow_window // 2), slow_window // 2 + 1, device=target_device, dtype=torch.float32)
    fast_coords = torch.arange(-(fast_window // 2), fast_window // 2 + 1, device=target_device, dtype=torch.float32)
    slow_w = torch.exp(-(slow_coords**2) / (2 * sigma_slow**2))
    fast_w = torch.exp(-(fast_coords**2) / (2 * sigma_fast**2))
    spatial_k = torch.outer(slow_w, fast_w)
    spatial_kernel: Final[torch.Tensor] = (spatial_k / spatial_k.sum()).view(1, 1, slow_window, fast_window)
    
    padding_axial: Final[int] = (axial_window // 2) if enable_axial_filter else 0
    padding_slow: Final[int] = slow_window // 2
    padding_fast: Final[int] = fast_window // 2
    
    if enable_axial_filter:
        axial_coords = torch.arange(-(axial_window // 2), axial_window // 2 + 1, device=target_device, dtype=torch.float32)
        axial_w = torch.exp(-(axial_coords**2) / (2 * sigma_axial**2))
        axial_kernel: Final[torch.Tensor] = (axial_w / axial_w.sum()).view(1, 1, axial_window)

    output_tensor = torch.zeros_like(working_volume, dtype=torch.float32, device=target_device)
    total_lateral_elements: Final[int] = slow_count * fast_count

    for axial_start in range(0, axial_count, axial_chunk_size):
        axial_end = min(axial_start + axial_chunk_size, axial_count)
        
        adjusted_start = max(0, axial_start - padding_axial)
        adjusted_end = min(axial_count, axial_end + padding_axial)
        
        raw_chunk = working_volume[:, adjusted_start:adjusted_end, :]
        head_pad = padding_axial - (axial_start - adjusted_start)
        tail_pad = padding_axial - (adjusted_end - axial_end)
        
        if head_pad > 0 or tail_pad > 0:
            chunk_np = raw_chunk.detach().cpu().numpy()
            chunk_np = np.pad(chunk_np, ((0, 0), (head_pad, tail_pad), (0, 0)), mode="reflect")
            axial_chunk = torch.from_numpy(chunk_np).to(target_device).float()
        else:
            axial_chunk = raw_chunk.clone()
            
        axial_chunk = axial_chunk.permute(1, 0, 2).unsqueeze(1)
        padded_spatial_chunk = torch_functional.pad(
            axial_chunk, (padding_fast, padding_fast, padding_slow, padding_slow), mode="reflect"
        )
        
        spatial_mean = torch_functional.conv2d(padded_spatial_chunk, spatial_kernel)
        
        if enable_axial_filter:
            axial_profile = spatial_mean.squeeze(1).permute(1, 2, 0).reshape(1, total_lateral_elements, -1)
            
            if padding_axial > 0:
                left_mirror = axial_profile[..., 1 : padding_axial + 1].flip(dims=[-1])
                right_mirror = axial_profile[..., -padding_axial - 1 : -1].flip(dims=[-1])
                padded_axial_profile = torch.cat([left_mirror, axial_profile, right_mirror], dim=-1)
            else:
                padded_axial_profile = axial_profile
            
            expanded_kernel = axial_kernel.expand(total_lateral_elements, 1, -1)
            axial_mean = torch_functional.conv1d(padded_axial_profile, expanded_kernel, groups=total_lateral_elements)
            axial_mean = axial_mean[..., padding_axial : padding_axial + (axial_end - axial_start)]
            spatial_mean = axial_mean.view(slow_count, fast_count, -1).permute(2, 0, 1).unsqueeze(1)

        output_tensor[:, axial_start:axial_end, :] = spatial_mean.squeeze(1).permute(1, 0, 2)
        
        del axial_chunk, padded_spatial_chunk, spatial_mean
        if enable_axial_filter:
            del axial_profile, padded_axial_profile, axial_mean, expanded_kernel
        reclaim_system_memory()

    if resolve_to_numpy:
        return output_tensor.detach().cpu().numpy()
    return output_tensor