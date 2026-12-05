import gc
import math
from typing import Final

import numpy as np
import torch
from napari.layers import Image
from napari.utils.notifications import show_error
import os

def auto_contrast_split_quad(
    img: torch.Tensor,
    lower_percentileA: float = 1.0,
    upper_percentileA: float = 99.0,
    lower_percentileB: float = 1.0,
    upper_percentileB: float = 99.0,
    lower_percentileC: float = 1.0,
    upper_percentileC: float = 99.0,
    lower_percentileD: float = 1.0,
    upper_percentileD: float = 99.0,
    num_averages: int = 1,
) -> torch.Tensor:
    
    n = num_averages

    if n == 0:
        n = 1
    
    if img.ndim == 3:
        center = img.shape[0] // 2

        half = n // 2
        if n % 2 == 1:  # odd
            temp_frame = img[center-half : center+half+1]
        else:           # even
            temp_frame = img[center-half : center+half]

        temp_frame = torch.mean(temp_frame, dim=0)

        mmax = temp_frame.max()

        temp_frameA = temp_frame[0::4,:]
        # vmin1, vmax1 = np.percentile(temp_frameA, (lower_percentileA, upper_percentileA))
        qs = torch.tensor([lower_percentileA, upper_percentileA], dtype=torch.float32, device=temp_frameA.device) / 100.0
        vmin1, vmax1 = torch.quantile(temp_frameA, qs)

        dataA = img.data[:,0::4,:]
        dataA = dataA - vmin1
        dataA = dataA / (vmax1 - vmin1) #normalize to 0-1
        img.data[:,0::4,:] = dataA * mmax

        temp_frameB = temp_frame[1::4,:]
        # vmin2, vmax2 = np.percentile(temp_frameB, (lower_percentileB, upper_percentileB))
        qs = torch.tensor([lower_percentileB, upper_percentileB], dtype=torch.float32, device=temp_frameB.device) / 100.0
        vmin2, vmax2 = torch.quantile(temp_frameB, qs)

        dataB = img.data[:,1::4,:]
        dataB = dataB - vmin2
        dataB = dataB / (vmax2 - vmin2) #normalize to 0-1
        img.data[:,1::4,:] = dataB * mmax

        temp_frameC = temp_frame[2::4,:]
        # vmin3, vmax3 = np.percentile(temp_frameC, (lower_percentileC, upper_percentileC))
        qs = torch.tensor([lower_percentileC, upper_percentileC], dtype=torch.float32, device=temp_frameC.device) / 100.0
        vmin3, vmax3 = torch.quantile(temp_frameC, qs)

        dataC = img.data[:,2::4,:]
        dataC = dataC - vmin3
        dataC = dataC / (vmax3 - vmin3) #normalize to 0-1
        img.data[:,2::4,:] = dataC * mmax

        temp_frameD = temp_frame[3::4,:]
        # vmin4, vmax4 = np.percentile(temp_frameD, (lower_percentileD, upper_percentileD))
        qs = torch.tensor([lower_percentileD, upper_percentileD], dtype=torch.float32, device=temp_frameD.device) / 100.0
        vmin4, vmax4 = torch.quantile(temp_frameD, qs)

        dataD = img.data[:,3::4,:]
        dataD = dataD - vmin4
        dataD = dataD / (vmax4 - vmin4) #normalize to 0-1
        img.data[:,3::4,:] = dataD * mmax

    else:
        show_error("Input image must be 2D or 3D.")

    return img

def auto_contrast_split(
    img: torch.Tensor,
    lower_percentileA: float = 1.0,
    upper_percentileA: float = 99.0,
    lower_percentileB: float = 1.0,
    upper_percentileB: float = 99.0,
    num_averages: int = 1,
) -> torch.Tensor:
    
    n = num_averages

    if n == 0:
        n = 1
    
    if img.ndim == 3:
        center = img.shape[0] // 2

        half = n // 2
        if n % 2 == 1:  # odd
            temp_frame = img[center-half : center+half+1]
        else:           # even
            temp_frame = img[center-half : center+half]

        temp_frame = torch.mean(temp_frame, dim=0)

        mmax = temp_frame.max()

        temp_frameA = temp_frame[0::2,:]
        # vmin1, vmax1 = np.percentile(temp_frameA, (lower_percentileA, upper_percentileA))
        qs = torch.tensor([lower_percentileA, upper_percentileA], dtype=torch.float32, device=temp_frameA.device) / 100.0
        vmin1, vmax1 = torch.quantile(temp_frameA, qs)

        dataA = img.data[:,0::2,:]
        dataA = dataA - vmin1
        dataA = dataA / (vmax1 - vmin1) #normalize to 0-1
        img.data[:,0::2,:] = dataA * mmax

        temp_frameB = temp_frame[1::2,:]
        # vmin2, vmax2 = np.percentile(temp_frameB, (lower_percentileB, upper_percentileB))
        qs = torch.tensor([lower_percentileB, upper_percentileB], dtype=torch.float32, device=temp_frameB.device) / 100.0
        vmin2, vmax2 = torch.quantile(temp_frameB, qs)

        dataB = img.data[:,1::2,:]
        dataB = dataB - vmin2
        dataB = dataB / (vmax2 - vmin2) #normalize to 0-1
        img.data[:,1::2,:] = dataB * mmax

    else:
        show_error("Input image must be 2D or 3D.")

    return img

def auto_contrast(
    img: Image,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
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


def desine(frame: torch.Tensor, mode = "bilinear", transpose: bool = True, scale_fac: int = 2) -> torch.Tensor:
    def desine_torch_2D(frame: torch.Tensor, mode = "bilinear", transpose: bool = True) -> torch.Tensor:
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
        y = torch.nn.functional.grid_sample(
            x, grid, mode=mode, padding_mode="zeros", align_corners=True
        ).squeeze(0).squeeze(0)  # [H, W]

        if transpose:
            y = y.t()

        return y

    def desine_torch_3d(frame: torch.Tensor, mode = "bilinear", transpose: bool = True, scale_fac: int = 1) -> torch.Tensor:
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
            x = torch.nn.functional.interpolate(
                x,
                scale_factor=(1.0, scale_fac),  # explicit output size
                mode='bilinear',
                align_corners=False
            )

            # Sample (bilinear = linear along each axis; zeros outside)
            x = torch.nn.functional.grid_sample(
                x, grid, mode=mode, padding_mode="zeros", align_corners=True
            )

            #down sample image
            x = torch.nn.functional.interpolate(
                x,
                scale_factor=(1.0, 1.0/scale_fac),  # explicit output size
                mode='bilinear',
                align_corners=False
            )

            y[i] = x.squeeze(0).squeeze(0)  # [D,H,W]


        # undo permutation
        if transpose:
            y = y.permute(0, 2, 1)  # back to [D,H,W]

        return y

    if frame.dim() == 2:
        return desine_torch_2D(frame, mode=mode, transpose=transpose)
    elif frame.dim() == 3:
        return desine_torch_3d(frame, mode=mode, transpose=transpose, scale_fac=scale_fac)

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

    print(f"Generating OCTA using {calc.name} method on device: {device.type}")
    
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


# ==============================================================================
# SECTION 5: DATA ROUTING, HARDWARE ACCELERATION & MEMORY ISOLATION
# ==============================================================================

def reclaim_system_memory() -> None:
    """
    Performs pure memory reclamation across disparate hardware execution backends.
    
    Triggers systematic garbage collection sweeps and flushes specialized device 
    allocator caches to unmap unreferenced memory chunks.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def calculate_axial_chunk_size(
    slow_dimension: int, 
    fast_dimension: int, 
    axial_window: int = 3,
    safety_factor: float = 0.5,
    device: torch.device | None = None
) -> int:
    """
    Calculates the maximum stable axial layers per chunk based on system RAM/VRAM capacity.

    Ensures the memory allocation footprint remains bounded throughout processing 
    to prevent dynamic mid-loop allocator crashes across CPU, MPS, or CUDA devices.

    Parameters:
        slow_dimension (int): Count of transverse cross-sections (Slow-scan size, S).
        fast_dimension (int): Count of axial scans per cross-section (Fast-scan size, F).
        axial_window (int): Total diameter of depth filter window to establish boundaries.
        safety_factor (float): Fraction of available memory safely allocated for runtime use.
        device (torch.device | None): Targeted execution hardware context.

    Returns:
        int: Maximum permitted axial depth layers (Z-slices) per single processing step.
    """
    target_device: Final[torch.device] = device if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    
    if target_device.type == "cuda":
        try:
            free_memory_bytes, _ = torch.cuda.mem_get_info(target_device)
        except Exception:
            free_memory_bytes = 1024 * 1024 * 1024 * 2
    else:
        try:
            pages_available: Final[int] = os.sysconf("SC_AVPHYS_PAGES")
            page_size_bytes: Final[int] = os.sysconf("SC_PAGE_SIZE")
            free_memory_bytes = pages_available * page_size_bytes
        except (AttributeError, ValueError):
            free_memory_bytes = 1024 * 1024 * 1024 * 4

    bytes_per_axial_layer: Final[float] = slow_dimension * fast_dimension * 4 * 6.0 
    recommended_chunk: Final[int] = int((free_memory_bytes * safety_factor) // bytes_per_axial_layer)
    
    padding_axial: Final[int] = axial_window // 2
    minimum_viable_chunk: Final[int] = padding_axial + 1
    
    return max(minimum_viable_chunk, recommended_chunk)


##### Chunk 2/2: High-Performance Stateless Volumetric Spatial-Axial Filtration Pipeline

##### Chunk 2/2: High-Performance Stateless Volumetric Spatial-Axial Filtration Pipeline

def apply_spatial_axial_averaging(
    volume: np.ndarray | torch.Tensor,
    slow_window: int = 3,
    fast_window: int = 3,
    axial_window: int = 3,
    sigma_slow: float = 0.0,
    sigma_fast: float = 0.0,
    sigma_axial: float = 0.0,
    enable_axial_filter: bool = True,
    device_override: str | torch.device | None = None,
    return_as_numpy: bool = False
) -> torch.Tensor | np.ndarray:
    """
    Executes raw linear-domain spatial/axial filtration on massive unscaled OCT volumes.

    Features automated equivalent variance scale-space mapping. If any directional sigma
    parameter is set less than or equal to 0.0, it computes the exact discrete Gaussian sigma
    required to mathematically approximate a uniform boxcar block average of that window width.

    Parameters:
        volume (np.ndarray | torch.Tensor): Input 3D structural data [Slow, Axial, Fast].
        slow_window (int): Horizontal kernel diameter (transverse B-scan dimension).
        fast_window (int): Transverse A-scan kernel diameter within individual B-scans.
        axial_window (int): Depth dimension filtration window diameter.
        sigma_slow (float): Variance factor across B-scans. Set <= 0.0 to auto-simulate block filter.
        sigma_fast (float): Variance factor across A-scans. Set <= 0.0 to auto-simulate block filter.
        sigma_axial (float): Variance factor across depth. Set <= 0.0 to auto-simulate block filter.
        enable_axial_filter (bool): Toggles sequential deep axial filtering passes.
        device_override (str | torch.device | None): Optional hardware target placement context.
        return_as_numpy (bool): If True, delivers detached CPU NumPy array instead of Tensor.

    Returns:
        torch.Tensor | np.ndarray: Refactored structural volume wrapped to design constraints.
    """
    input_tensor: Final[torch.Tensor] = torch.as_tensor(volume)
    
    if device_override is not None:
        target_device: Final[torch.device] = torch.device(device_override)
    else:
        if input_tensor.is_cuda:
            target_device = input_tensor.device
        elif hasattr(torch, "mps") and input_tensor.is_mps:
            target_device = input_tensor.device
        else:
            target_device = torch.device(
                "cuda" if torch.cuda.is_available() 
                else ("mps" if hasattr(torch, "mps") and torch.backends.mps.is_available() else "cpu")
            )

    working_volume: Final[torch.Tensor] = (
        input_tensor.to(device=target_device, dtype=torch.float32)
        if input_tensor.device != target_device or input_tensor.dtype != torch.float32
        else input_tensor
    )
    
    slow_count, axial_count, fast_count = working_volume.shape
    
    padding_axial: Final[int] = (axial_window // 2) if enable_axial_filter else 0
    padding_slow: Final[int] = slow_window // 2
    padding_fast: Final[int] = fast_window // 2
    
    # ==============================================================================
    # EQUATION: Scale-Space Second Moment Equivalent Sigma Mapping
    # SCIENTIFIC DISCIPLINE: Digital Signal Processing / Multi-Scale Representation
    # LOCAL ALIAS MAPPING:
    #   - effective_sigma_slow  <--> Transverse B-scan scale parameter (σ_x)
    #   - effective_sigma_fast  <--> Transverse A-scan scale parameter (σ_y)
    #   - effective_sigma_axial <--> Axial coherence gate depth scale parameter (σ_z)
    #
    # Derivation: For a discrete uniform sequence of length W, Variance = (W^2 - 1) / 12.
    # Setting σ^2 directly to this value replicates the spatial distribution footprint.
    # ==============================================================================
    effective_sigma_slow: Final[float] = (
        ((slow_window**2 - 1) / 12.0) ** 0.5 if sigma_slow <= 0.0 else sigma_slow
    )
    effective_sigma_fast: Final[float] = (
        ((fast_window**2 - 1) / 12.0) ** 0.5 if sigma_fast <= 0.0 else sigma_fast
    )
    effective_sigma_axial: Final[float] = (
        ((axial_window**2 - 1) / 12.0) ** 0.5 if sigma_axial <= 0.0 else sigma_axial
    )

    axial_chunk_size: Final[int] = calculate_axial_chunk_size(
        slow_count, fast_count, axial_window=axial_window, safety_factor=0.45, device=target_device
    )
    
    # 2D Gaussian Spatial Discretization using equivalent variance parameters
    slow_coords = torch.arange(-(slow_window // 2), slow_window // 2 + 1, device=target_device, dtype=torch.float32)
    fast_coords = torch.arange(-(fast_window // 2), fast_window // 2 + 1, device=target_device, dtype=torch.float32)
    slow_weights = torch.exp(-(slow_coords**2) / (2 * effective_sigma_slow**2))
    fast_weights = torch.exp(-(fast_coords**2) / (2 * effective_sigma_fast**2))
    spatial_outer = torch.outer(slow_weights, fast_weights)
    spatial_kernel: Final[torch.Tensor] = (spatial_outer / spatial_outer.sum()).view(1, 1, slow_window, fast_window)
    
    # Generate axial 1D filtering kernel reshaped as a 2D vertical slit to avoid grouped 1D kernel overhead
    if enable_axial_filter:
        axial_coords = torch.arange(-(axial_window // 2), axial_window // 2 + 1, device=target_device, dtype=torch.float32)
        axial_weights = torch.exp(-(axial_coords**2) / (2 * effective_sigma_axial**2))
        axial_kernel_2d: Final[torch.Tensor] = (axial_weights / axial_weights.sum()).view(1, 1, axial_window, 1)

    processed_chunks: list[torch.Tensor] = []

    # Iterate through the volume, extracting slices directly to eliminate up-front allocation steps
    for axial_start in range(0, axial_count, axial_chunk_size):
        axial_end = min(axial_start + axial_chunk_size, axial_count)
        
        # Pull low-overhead, loose boundary bounds directly from the unpadded base volume
        adjusted_start = max(0, axial_start - padding_axial)
        adjusted_end = min(axial_count, axial_end + padding_axial)
        
        raw_chunk = working_volume[:, adjusted_start:adjusted_end, :]
        head_pad = padding_axial - (axial_start - adjusted_start)
        tail_pad = padding_axial - (adjusted_end - axial_end)
        
        # Apply 1D reflection padding on the small chunk tensor to keep it safe against 4D exceptions
        # Layout: [Slow, Axial, Fast] -> permute to 3D layout [Slow, Fast, Axial] for optimized reflection
        if head_pad > 0 or tail_pad > 0:
            permuted_chunk = raw_chunk.permute(0, 2, 1)
            padded_chunk_raw = torch.nn.functional.pad(
                permuted_chunk, (head_pad, tail_pad), mode="reflect"
            ).permute(0, 2, 1)
        else:
            padded_chunk_raw = raw_chunk
            
        # Re-index spatial grid format for batched 2D convolutions [Axial, 1, Slow, Fast]
        axial_chunk = padded_chunk_raw.permute(1, 0, 2).unsqueeze(1)
        padded_spatial_chunk = torch.nn.functional.pad(
            axial_chunk, (padding_fast, padding_fast, padding_slow, padding_slow), mode="reflect"
        )
        
        spatial_mean = torch.nn.functional.conv2d(padded_spatial_chunk, spatial_kernel)
        
        if enable_axial_filter:
            # Layout conversion: [Axial_ext, 1, Slow, Fast] -> permute to [Fast, 1, Axial_ext, Slow]
            axial_input_2d = spatial_mean.permute(3, 1, 0, 2)
            padded_axial_input = torch.nn.functional.pad(axial_input_2d, (0, 0, padding_axial, padding_axial), mode="reflect")
            
            # Run the depth convolution pass as a fast 2D single-kernel step instead of using slow grouped kernels
            axial_mean_2d = torch.nn.functional.conv2d(padded_axial_input, axial_kernel_2d)
            
            # Slice and restore back to [Slow, Axial_Chunk, Fast] mapping
            chunk_output = axial_mean_2d.squeeze(1)[..., padding_axial : padding_axial + (axial_end - axial_start), :].permute(2, 1, 0)
        else:
            chunk_output = spatial_mean[padding_axial : padding_axial + (axial_end - axial_start)].squeeze(1).permute(1, 0, 2)
            
        processed_chunks.append(chunk_output)
        
        del padded_chunk_raw, axial_chunk, padded_spatial_chunk, spatial_mean, chunk_output
        if enable_axial_filter:
            del axial_input_2d, padded_axial_input, axial_mean_2d
        reclaim_system_memory()

    # Consolidate processed slices into a single fresh immutable array at the boundary
    output_tensor: Final[torch.Tensor] = torch.cat(processed_chunks, dim=1)
    
    if return_as_numpy:
        return output_tensor.detach().cpu().numpy()
    return output_tensor
