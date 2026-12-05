from typing import Literal
from napari_cool_tools_oct_preproc._oct_preproc_func import auto_contrast, desine, generate_octa, apply_spatial_axial_averaging, reclaim_system_memory
import torch
# # # # from napari_cool_tools_io import viewer, device
from napari_cool_tools_io import viewer_context, device
from napari.layers import Image, Layer, Labels
from napari.qt.threading import thread_worker
from napari.utils.notifications import show_info, show_error
from napari_cool_tools_oct_preproc import OCTACalc


import numpy as np
from magicgui import magic_factory

def auto_contrast_plugin(
    img: Image,
    lower_percentile: float = .27,
    upper_percentile: float = 99.73,
    num_averages: int = 1,
):
    auto_contrast(
        img,
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
        num_averages=num_averages,
    )



def unwarp_sine_plugin(
    img: Image,
    mode: Literal["bilinear","nearest","bicubic"] = "bilinear",
    align_corners: bool = False,
    transpose: bool = False,
    interpolation_fac: int = 2,
):
    unwarp_sine_thread(img, mode= mode, align_corners= align_corners, transpose=transpose, interpolation_fac=interpolation_fac) # type: ignore

    return

# # # # @thread_worker(connect={"yielded": viewer.add_layer})
@thread_worker(connect={"yielded": viewer_context.current.add_layer})
def unwarp_sine_thread(img: Image, mode: Literal["bilinear","nearest","bicubic"] = "bilinear", align_corners: bool = False, transpose: bool = False, interpolation_fac: int = 2):
    """"""

    show_info("Starting sine unwarping...")

    add_kwargs = {"name": f"{img.name}_unwarped"}
    input_data = torch.Tensor(img.data).to(device)
    output_data = desine(input_data, mode=mode, align_corners=align_corners,transpose=transpose, scale_fac=interpolation_fac)
    # output_data = desine(input_data, mode="bilinear", transpose=transpose, scale_fac=interpolation_fac)
    output_data_cpu = output_data.cpu().numpy()
    layer = Layer.create(output_data_cpu, add_kwargs, "image")

    del input_data, output_data
    # Clear cache to free up memory
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    show_info("Finished sine unwarping.")

    yield layer


from napari_cool_tools_vol_proc import ProjectionDir, ProjectionType
from napari_cool_tools_vol_proc._projection_tools_funcs import projection

def generate_enface_plugin(
    img: Layer,
    axis: ProjectionDir = ProjectionDir.EN_FACE,
    projection_type: ProjectionType = ProjectionType.MAX,
    desine_unwarp: bool = False,
):
    
    if img.data.ndim != 3:
        show_error("Input volume must be 3D.")
        return

    generate_enface_thread(img=img, axis=axis, projection_type=projection_type, desine_unwarp=desine_unwarp)


# # # # @thread_worker(connect={"yielded": viewer.add_layer})
@thread_worker(connect={"yielded": viewer_context.current.add_layer})
def generate_enface_thread(
    img: Layer,
    axis: ProjectionDir = ProjectionDir.EN_FACE,
    projection_type: ProjectionType = ProjectionType.MAX,
    desine_unwarp: bool = False,
):    
    if desine_unwarp:
        
        input_data = torch.Tensor(img.data).to(device)
        output_data = desine(input_data, mode="bilinear", transpose=False, scale_fac=2)
        output_data_cpu = output_data.cpu().numpy()
        del input_data, output_data
        # Clear cache to free up memory
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        output_data_cpu = projection(data=output_data_cpu, axis=axis.value, projection_type=projection_type.value)

        axis_suffix = ""
        if axis == ProjectionDir.EN_FACE:
            axis_suffix = "enface"
        elif axis == ProjectionDir.FAST_AXIS:
            axis_suffix = "fast_axis"
        elif axis == ProjectionDir.SLOW_AXIS:
            axis_suffix = "slow_axis"

        add_kwargs = {"name": f"{img.name}_{axis_suffix}"}
        layer = Layer.create(output_data_cpu, add_kwargs, "image")
        vmin, vmax = np.percentile(output_data_cpu, (1, 99))
        layer.contrast_limits = (float(vmin), float(vmax))

        yield layer

    else:
        output_data_cpu = projection(data=img.data, axis=axis.value, projection_type=projection_type.value)

        axis_suffix = ""
        if axis == ProjectionDir.EN_FACE:
            axis_suffix = "enface"
        elif axis == ProjectionDir.FAST_AXIS:
            axis_suffix = "fast_axis"
        elif axis == ProjectionDir.SLOW_AXIS:
            axis_suffix = "slow_axis"

        add_kwargs = {"name": f"{img.name}_{axis_suffix}"}
        layer = Layer.create(output_data_cpu, add_kwargs, "image")
        vmin, vmax = np.percentile(output_data_cpu, (1, 99))
        layer.contrast_limits = (float(vmin), float(vmax))

        yield layer

    

def generate_pseudocolor_enface_plugin(
    img: Layer,
    desine_unwarp: bool = False,
    crop: int = 10, blue_blend: bool = True
):      
    if img.data.ndim != 3:
        show_error("Input volume must be 3D.")
        return

    generate_pseudocolor_enface_thread(img=img, desine_unwarp=desine_unwarp, crop=crop, blue_blend=blue_blend)


# # # # @thread_worker(connect={"yielded": viewer.add_layer})
@thread_worker(connect={"yielded": viewer_context.current.add_layer})
def generate_pseudocolor_enface_thread(img: Layer,
    desine_unwarp: bool = False,
    crop: int = 0, blue_blend: bool = True
    ):
    

    data = img.data

    if desine_unwarp:
        input_data = torch.Tensor(data).to(device)
        output_data = desine(input_data, mode="bilinear", transpose=False, scale_fac=2)
        data = output_data.cpu().numpy()

        del input_data, output_data
        # Clear cache to free up memory
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    output_mean = projection(data=data, axis=ProjectionDir.EN_FACE.value, projection_type=ProjectionType.MEAN.value,crop=crop)
    vmin, vmax = np.percentile(output_mean, (5, 99))
    output_mean = np.clip(output_mean, vmin, vmax)
    output_mean = (output_mean - vmin) / (vmax - vmin)


    # output_max = projection(data=data, axis=ProjectionDir.EN_FACE.value, projection_type=ProjectionType.MAX.value,crop=crop)
    # output_max = np.log10(output_max + 1e-6)  # log scale

    #1 (Choose One option to generate enface max) generate enface max projection by iterative max selection
    output_max = np.zeros_like(output_mean)

    display = data.copy()

    H, D, C = display.shape
    row_idx = np.arange(H)[:, None]
    chan_idx = np.arange(C)[None, :]

    for i in range(20):
        indices = np.argmax(display, axis=1)
        output_max += display[row_idx, indices, chan_idx]
        display[row_idx, indices, chan_idx] = -np.inf
    
    output_max = output_max / 20

    vmin, vmax = np.percentile(output_max, (5, 99))
    output_max = np.clip(output_max, vmin, vmax)
    output_max = (output_max - vmin) / (vmax - vmin)

    if blue_blend:
        #generate pseudo color image blend with blue color blend
        B = output_max*0.4
        G = output_max*0.5 + output_mean*0.2
        R = output_mean
    else:
        # generate pseudo color image blend without blue color blend
        B = np.zeros_like(output_max)
        G = output_max*0.5 + output_mean*0.2
        R = output_mean
        
    output_rgb = np.stack([R, G, B], axis=-1)   # (H, W, 3)

    output_rgb = (output_rgb * 255).astype(np.uint8)


    yield Layer.create(
        output_rgb,
        {
            "name": f"{img.name}_pseudocolor_enface",
            "rgb": True,
        },
        "image",
    )

    # yield Layer.create(output_rgb, {"name": f"{img.name}_pseudocolor_enface"}, "image")


def generate_octa_plugin(
    img: Image,
    mscans: int = 3,
    calc: OCTACalc = OCTACalc.STD,
):
    """"""
    generate_octa_thread(img=img, mscans=mscans, calc=calc)
    
    return


# # # # @thread_worker(connect={"yielded": viewer.add_layer})
@thread_worker(connect={"yielded": viewer_context.current.add_layer})
def generate_octa_thread(
    img: Image,
    mscans: int = 3,
    calc: OCTACalc = OCTACalc.STD,
):
    """"""

    show_info("OCTA processing thread started")

    name = f"{img.name}_{calc.name}"
    layer_type = "image"
    add_kwargs = {"name": name}

    out_data = generate_octa(img.data, mscans=mscans, calc=calc)
    out_layer = Layer.create(out_data, add_kwargs, layer_type)
    yield out_layer

    show_info("OCTA processing thread completed")


def generate_axial_averaging_plugin(
    img: Image,
    slow_window: int = 3,
    fast_window: int = 3,
    axial_window: int = 3,
    sigma_slow: float = 0.6,
    sigma_fast: float = 0.6,
    sigma_axial: float = 0.6,
    enable_axial_filter: bool = True,
    device_override: Literal["cpu","cuda"] = "cuda",
    # return_as_numpy: bool = True,
):
    """"""
    generate_axial_averaging_thread(
        img=img,
        slow_window=slow_window,
        fast_window=fast_window,
        axial_window=axial_window,
        sigma_slow=sigma_slow,
        sigma_fast=sigma_fast,
        sigma_axial=sigma_axial,
        enable_axial_filter=enable_axial_filter,
        device_override=device_override,
        return_as_numpy=True,
    )
    
    return


# # # # @thread_worker(connect={"yielded": viewer.add_layer})
@thread_worker(connect={"yielded": viewer_context.current.add_layer})
def generate_axial_averaging_thread(
    img: Image,
    slow_window: int = 3,
    fast_window: int = 3,
    axial_window: int = 3,
    sigma_slow: float = 0.6,
    sigma_fast: float = 0.6,
    sigma_axial: float = 0.6,
    enable_axial_filter: bool = True,
    device_override: Literal["cpu","cuda"] = "cuda",
    return_as_numpy: bool = True,
):
    """"""

    show_info("Spatial Axial Averaging kernel processing thread started")

    name = f"{img.name}_3D_avg"
    layer_type = "image"
    add_kwargs = {"name": name}
    out_data = apply_spatial_axial_averaging(
        volume=img.data,
        slow_window=slow_window,
        fast_window=fast_window,
        axial_window=axial_window,
        sigma_slow=sigma_slow,
        sigma_fast=sigma_fast,
        sigma_axial=sigma_axial,
        enable_axial_filter=enable_axial_filter,
        device_override=device_override,
        return_as_numpy=return_as_numpy,
    )
    reclaim_system_memory()
    out_layer = Layer.create(out_data, add_kwargs, layer_type)
    yield out_layer

    show_info("OCTA processing thread completed")