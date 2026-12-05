import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pyvista as pv
import numpy as np
from scipy.linalg import lstsq
from scipy.interpolate import splprep, splev
import pandas as pd
from datetime import datetime
from scipy.ndimage import uniform_filter
import tkinter as tk
from tqdm import tqdm
from tkinter import filedialog


# ─────────────────────────────────────────────────────────────
#  Utility helpers (unchanged from original)
# ─────────────────────────────────────────────────────────────

def bresenham_line(x0, y0, x1, y1):
    points = []
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy; x0 += sx
        if e2 < dx:
            err += dx; y0 += sy
    x_coords, y_coords = zip(*points)
    return np.array(x_coords), np.array(y_coords)


def convert_spherical(coord):
    theta_x, theta_y, r = coord
    theta = np.arctan2(theta_x, theta_y)
    phi   = np.sqrt(theta_x**2 + theta_y**2)
    x = r * np.sin(phi) * np.cos(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(phi)
    return (x, y, z)


def fit_sphere(points):
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    A = np.c_[2*x, 2*y, 2*z, np.ones(len(points))]
    b = x**2 + y**2 + z**2
    c, _, _, _ = lstsq(A, b)
    x_c, y_c, z_c, d = c
    radius = np.sqrt(x_c**2 + y_c**2 + z_c**2 + d)
    return (x_c, y_c, z_c), radius


def circular_mask(data, center, radius):
    y_dim, z_dim, x_dim = data.shape
    Y, X = np.ogrid[:y_dim, :x_dim]
    dist2 = (X - center[1])**2 + (Y - center[0])**2
    mask_2d = dist2 <= radius**2
    return mask_2d[:, None, :].repeat(z_dim, axis=1)


def sphere_cut(sphere_center, sphere_radius, hole_diameter):
    hole_radius = hole_diameter / 2
    h = np.sqrt(sphere_radius**2 - hole_radius**2)
    return sphere_center[2] - h


def log_time(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")


def load_files():
    root = tk.Tk()
    root.withdraw()
    data_file = filedialog.askopenfilename(
        title="Select Data File",
        filetypes=[("NumPy files", "*.npy"), ("All files", "*.*")]
    )
    if not data_file:
        print("No data file selected.")
        return None
    data = np.load(data_file)
    print(f"Loaded data shape: {data.shape}")
    return data



# ─────────────────────────────────────────────────────────────
#  Pseudocolor enface image generation
# ─────────────────────────────────────────────────────────────

def build_enface_rgb(data, desine_fn=None):
    """
    Generate a pseudocolor enface RGB image from the 3D volume.
    Returns an (Y, X, 3) uint8 array that can be used to colour
    point cloud voxels by their (Y, X) position.

    Parameters
    ----------
    data      : (Y, Z, X) volume array
    desine_fn : optional callable to remove vertical banding artefacts.
                Pass your desine function if available, otherwise leave None.
    """
    display = data.astype(np.float32)

    # ── Mean projection ───────────────────────────────────────────────────────
    enface_mean = np.mean(display, axis=1)           # (Y, X)
    if desine_fn is not None:
        enface_mean = desine_fn(enface_mean)
    vmin, vmax = np.percentile(enface_mean, (5, 99))
    enface_mean = np.clip(enface_mean, vmin, vmax)
    enface_mean = (enface_mean - vmin) / (vmax - vmin + 1e-8)

    # ── Max projection ────────────────────────────────────────────────────────
    enface_max = np.max(display, axis=1)             # (Y, X)
    if desine_fn is not None:
        enface_max = desine_fn(enface_max)
    enface_max = np.log10(enface_max + 1e-6)
    vmin, vmax = np.percentile(enface_max, (5, 99))
    enface_max = np.clip(enface_max, vmin, vmax)
    enface_max = (enface_max - vmin) / (vmax - vmin + 1e-8)

    # ── Pseudocolor blend (blue channel included) ─────────────────────────────
    R = enface_mean *1.5
    G = enface_max * 0.5 + enface_mean * 0.2
    B = enface_max * 0.4

    rgb = np.stack([R, G, B], axis=-1)               # (Y, X, 3) float [0,1]
    rgb = np.clip(rgb, 0, 1)
    return (rgb * 255).astype(np.uint8)              # (Y, X, 3) uint8

# ─────────────────────────────────────────────────────────────
#  Core: curve-correct EVERY voxel in the volume
# ─────────────────────────────────────────────────────────────

def sphere_fit_volume(
    data,
    n=1.333,
    reference_arm_shift=9.2,
    imaging_range=6.0,
    pivot_point=19.2,
    scan_angle=102.0,
    intensity_threshold=0.02,   # fraction of max – voxels below this are dropped
    alpha_gamma=0.5,             # gamma applied to opacity curve  (<1 = brighter overall)
    brightness_boost=3.0,        # multiplier on final opacity (>1 = brighter)
    z_truncate=0,                # pixels to strip from the bottom of Z axis (axis-1)
):
    """
    Apply spherical-to-Cartesian curve correction to *every* voxel in `data`,
    then return:
        cart_coords  – (N, 3) float32 corrected XYZ positions  (mm)
        opacities    – (N,)   float32 normalised intensity [0, 1] after threshold
    Only voxels whose normalised intensity >= intensity_threshold are returned.

    Parameters
    ----------
    data               : (Y, Z, X) uint8/float volume
    n                  : refractive index of the medium
    reference_arm_shift: reference arm offset (mm)
    imaging_range      : axial imaging depth in air (mm)
    pivot_point        : pivot distance (mm)
    scan_angle         : full angular scan range (degrees)
    intensity_threshold: normalised intensity cut-off  [0, 1]
    alpha_gamma        : gamma for opacity mapping (higher → more transparent for mid values)
    z_truncate         : number of pixels to remove from the far (bottom) end of the Z axis
    """
    log_time("sphere_fit_volume: building coordinate grids …")

    # ── Z truncation: strip noisy bottom slices before any other processing ───
    if z_truncate > 0:
        y_shape, z_shape, x_shape = data.shape
        z_truncate = min(int(z_truncate), z_shape - 1)   # guard over-truncation
        data = data[:, :z_shape - z_truncate, :]          # axis-1 is Z (depth)
        log_time(f"sphere_fit_volume: truncated {z_truncate} Z pixels, "
                 f"new Z depth = {data.shape[1]}")

    # shape unpacked AFTER truncation so z_shape reflects the clipped volume
    y_shape, z_shape, x_shape = data.shape
    # ── Optical / geometric parameters ────────────────────────────────────────
    imaging_range_eff  = imaging_range / n
    pixel_spacing      = imaging_range_eff / z_shape
    reference_arm_eff  = (reference_arm_shift * 0.5) / n
    padding_pixel      = int((pivot_point - imaging_range_eff - reference_arm_eff) / pixel_spacing)
    center             = np.array([x_shape * 0.5, y_shape * 0.5])

    # ── Ensure uint8 for RAM efficiency ──────────────────────────────────────
    # Cast to uint8 first (1 byte/voxel) so the full volume and threshold mask
    # stay cheap; we only upcast the small surviving subset later.
    if data.dtype != np.uint8:
        vmax_raw = data.max()
        if vmax_raw == 0:
            raise ValueError("Data array is all-zero before masking.")
        data = (data.astype(np.float32) * (255.0 / vmax_raw)).astype(np.uint8)

    # ── Apply circular FOV mask (removes edge artefacts) — stays uint8 ───────
    radius = int(x_shape * 0.45)
    circ   = circular_mask(data, center.astype(int), radius)
    data   = np.where(circ, data, np.uint8(0))   # still uint8, no upcast

    # ── Compute threshold in uint8 space (avoids creating a float32 volume) ──
    vmax = data.max()                             # uint8 max (≤ 255)
    if vmax == 0:
        raise ValueError("Data array is all-zero after masking.")
    thresh_uint8 = np.uint8(max(1, int(intensity_threshold * vmax)))

    # ── Build index grids for all three axes ──────────────────────────────────
    #    data layout: axis-0 = Y (slow scan), axis-1 = Z (depth), axis-2 = X (fast scan)
    y_idx = np.arange(y_shape, dtype=np.float32)
    z_idx = np.arange(z_shape, dtype=np.float32)
    x_idx = np.arange(x_shape, dtype=np.float32)

    # meshgrid → each (Y, Z, X)
    Y3, Z3, X3 = np.meshgrid(y_idx, z_idx, x_idx, indexing='ij')

    # ── Flatten everything and threshold in uint8 space ───────────────────────
    log_time(f"sphere_fit_volume: thresholding at {intensity_threshold*100:.1f}% of max …")
    I_u8     = data.ravel()                       # uint8, 1 byte/voxel
    keep     = I_u8 >= thresh_uint8               # bool mask, 1 byte/voxel
    Y_flat   = Y3.ravel()[keep]
    Z_flat   = Z3.ravel()[keep]
    X_flat   = X3.ravel()[keep]

    # ── Only NOW upcast intensities for the surviving voxels ──────────────────
    I_flat   = I_u8[keep].astype(np.float32) / float(vmax)   # normalised [0, 1]

    log_time(f"sphere_fit_volume: {keep.sum():,} voxels retained out of {keep.size:,}")

    # ── Spherical → Cartesian (vectorised) ────────────────────────────────────
    p_t_x = ((X_flat - center[0]) / (x_shape / 2)) * (scan_angle / 2) * (np.pi / 180)
    p_t_y = ((Y_flat - center[1]) / (y_shape / 2)) * (scan_angle / 2) * (np.pi / 180)
    p_r   = Z_flat + padding_pixel

    theta   = np.arctan2(p_t_x, p_t_y)
    phi     = np.sqrt(p_t_x**2 + p_t_y**2)
    sin_phi = np.sin(phi);  cos_phi = np.cos(phi)
    cos_th  = np.cos(theta); sin_th  = np.sin(theta)

    x_cart = p_r * sin_phi * cos_th
    y_cart = p_r * sin_phi * sin_th
    z_cart = p_r * cos_phi

    cart_coords = np.column_stack((x_cart, y_cart, z_cart)).astype(np.float32) * pixel_spacing

    # ── Opacity: gamma-correct then brightness-boost the normalised intensity ──
    # Re-normalise so that threshold maps to 0 opacity, max maps to 1,
    # then multiply by brightness_boost and clip so values can't exceed 1.
    opacities = ((I_flat - intensity_threshold) / (1.0 - intensity_threshold)) ** alpha_gamma
    opacities = np.clip(opacities * brightness_boost, 0.0, 1.0).astype(np.float32)

    log_time("sphere_fit_volume: done.")
    return cart_coords, opacities, Y_flat.astype(np.int32), X_flat.astype(np.int32)


# ─────────────────────────────────────────────────────────────
#  Renderer
# ─────────────────────────────────────────────────────────────

def _build_surface_mesh(data, intensity_threshold, smooth_iterations=50):
    """
    Option A surface extraction:
      1. Run marching cubes on the RAW voxel array (regular grid assumed).
      2. Return the mesh — the caller then applies the spherical→Cartesian
         transform directly to the mesh vertices, exactly like the point cloud.

    Parameters
    ----------
    data                : (Y, Z, X) uint8 volume (pre-masked, pre-thresholded)
    intensity_threshold : isosurface level as a fraction of data.max()
    smooth_iterations   : Taubin smoothing passes (0 = off)
    """
    log_time("build_surface_mesh: running marching cubes …")
    y_shape, z_shape, x_shape = data.shape

    # ── Zero out sub-threshold voxels BEFORE marching cubes ──────────────────
    # Without this, noise below the threshold is still present in the grid and
    # can pull the surface boundary toward it.  Zeroing those voxels means
    # marching cubes only ever sees a clean step from 0 → signal at the surface.
    thresh_uint8 = np.uint8(max(1, int(intensity_threshold * data.max())))
    data_clean   = np.where(data >= thresh_uint8, data, np.uint8(0))

    # Wrap the thresholded array in a PyVista ImageData (uniform grid)
    grid = pv.ImageData()
    grid.dimensions = (x_shape, z_shape, y_shape)   # PyVista uses (X, Z, Y) order
    grid.spacing    = (1.0, 1.0, 1.0)               # voxel units; transform scales later
    # PyVista expects Fortran (column-major) order: X fastest, then Z, then Y
    grid.point_data["values"] = data_clean.transpose(2, 1, 0).ravel(order="F").astype(np.float32)

    # Isosurface sits just above zero so the contour runs along the clean signal boundary
    iso_level = float(thresh_uint8) * 0.5
    mesh = grid.contour([iso_level], scalars="values", method="marching_cubes")

    if mesh.n_points == 0:
        raise ValueError(
            f"Marching cubes produced no surface at threshold={intensity_threshold:.2f}. "
            "Try lowering intensity_threshold."
        )
    log_time(f"build_surface_mesh: {mesh.n_points:,} vertices, {mesh.n_cells:,} faces")

    if smooth_iterations > 0:
        log_time(f"build_surface_mesh: smoothing ({smooth_iterations} iterations) …")
        mesh = mesh.smooth_taubin(n_iter=smooth_iterations, pass_band=0.1)

    return mesh


def _apply_transform_to_mesh(mesh, y_shape, z_shape, x_shape,
                              n, reference_arm_shift, imaging_range,
                              pivot_point, scan_angle):
    """
    Apply the same spherical→Cartesian transform used for the point cloud,
    but operating on the mesh vertex positions instead of voxel indices.
    """
    imaging_range_eff = imaging_range / n
    pixel_spacing     = imaging_range_eff / z_shape
    reference_arm_eff = (reference_arm_shift * 0.5) / n
    padding_pixel     = int((pivot_point - imaging_range_eff - reference_arm_eff) / pixel_spacing)
    center            = np.array([x_shape * 0.5, y_shape * 0.5])

    # mesh.points is (N, 3) in the ImageData's (X, Z, Y) voxel space
    pts   = mesh.points.copy()
    X_v   = pts[:, 0]   # fast-scan index
    Z_v   = pts[:, 1]   # depth index
    Y_v   = pts[:, 2]   # slow-scan index

    p_t_x = ((X_v - center[0]) / (x_shape / 2)) * (scan_angle / 2) * (np.pi / 180)
    p_t_y = ((Y_v - center[1]) / (y_shape / 2)) * (scan_angle / 2) * (np.pi / 180)
    p_r   = Z_v + padding_pixel

    theta   = np.arctan2(p_t_x, p_t_y)
    phi     = np.sqrt(p_t_x**2 + p_t_y**2)
    sin_phi = np.sin(phi);   cos_phi = np.cos(phi)
    cos_th  = np.cos(theta); sin_th  = np.sin(theta)

    x_cart = (p_r * sin_phi * cos_th) * pixel_spacing
    y_cart = (p_r * sin_phi * sin_th) * pixel_spacing
    z_cart = (p_r * cos_phi)          * pixel_spacing

    mesh.points = np.column_stack((x_cart, y_cart, z_cart)).astype(np.float32)
    return mesh


def renderVolume(
    data,
    render_mode="points",        # "points"  → point cloud (original behaviour)
                                 # "surface" → marching-cubes isosurface mesh
    globe=False,
    corneal_diam=8.5,
    intensity_threshold=0.02,
    alpha_gamma=0.5,
    brightness_boost=3.0,
    point_size=2,
    cmap_name="inferno",
    use_pseudocolor=False,       # True = colour points from enface pseudocolor image
    desine_fn=None,              # optional desine function to pass to build_enface_rgb
    smooth_iterations=50,        # surface mode only: Taubin smoothing passes (0 = off)
    surface_opacity=1.0,         # surface mode only: overall mesh opacity
    z_truncate=0,                # pixels to strip from the high end of Z axis (axis-1)
    crop = 1,
    n=1.333,
    reference_arm_shift=9.2,
    imaging_range=12.0,
    pivot_point=19.2,
    scan_angle=102.0,
    # ── Animation ──────────────────────────────────────────────────────────
    save_gif=False,              # True to save a rotating orbit GIF instead of showing
    gif_path=r"C:\Users\benja\Downloads\rotation.gif",
    gif_n_frames=120,            # frames for a full 360° orbit
    gif_zoom=2.0,                # camera distance multiplier
    gif_elevation=0.4,           # 0=equatorial, 1=top-down; controls vertical angle
    preview_gif=False,           # True = show interactive view at frame-0 camera before saving GIF
):
    """
    Full-volume curve-corrected renderer.

    render_mode="points"  — point cloud with per-point intensity opacity (original)
    render_mode="surface" — marching-cubes isosurface with Cartesian transform applied
                            to mesh vertices (Option A).  Switch between modes by
                            changing render_mode at the call site; all other parameters
                            are shared.

    save_gif=True         — instead of opening an interactive window, saves an
                            orbiting 360° GIF to gif_path.  gif_elevation controls
                            how far above the volume the camera sits.
    """
    if render_mode not in ("points", "surface"):
        raise ValueError(f"render_mode must be 'points' or 'surface', got '{render_mode}'")

    log_time(f"renderVolume: mode='{render_mode}', gif={save_gif} …")
    plotter = pv.Plotter(window_size=[960, 540])

    # ── Lighting (shared by both modes) ───────────────────────────────────────
    light = pv.Light(position=(10, 10, 10), focal_point=(0, 0, 0), intensity=1.0)
    light.positional   = True
    light.cast_shadows = True
    plotter.add_light(light)
    plotter.set_background("black")

    y_shape, z_shape, x_shape = data.shape
    opacities = None   # set in points mode; used for weighted orbit centre

    # ── POINT CLOUD mode ──────────────────────────────────────────────────────
    if render_mode == "points":
        cart_coords, opacities, Y_flat, X_flat = sphere_fit_volume(
            data,
            n=n,
            reference_arm_shift=reference_arm_shift,
            imaging_range=imaging_range,
            pivot_point=pivot_point,
            scan_angle=scan_angle,
            intensity_threshold=intensity_threshold,
            alpha_gamma=alpha_gamma,
            brightness_boost=brightness_boost,
            z_truncate=z_truncate,
        )

        cloud = pv.PolyData(cart_coords)
        cloud["opacity"] = opacities

        if use_pseudocolor:
            # Sample RGB colour from the enface pseudocolor image at each
            # voxel's (Y, X) position.  Colours are independent of Z depth
            # — every voxel in the same column shares the same hue.
            rgb_map = build_enface_rgb(data, desine_fn=desine_fn)  # (Y, X, 3)
            # Clamp indices in case of any edge rounding
            Y_idx = np.clip(Y_flat, 0, rgb_map.shape[0] - 1)
            X_idx = np.clip(X_flat, 0, rgb_map.shape[1] - 1)
            point_colors = rgb_map[Y_idx, X_idx].astype(np.uint8)  # (N, 3)
            # Bake opacity into alpha channel — PyVista rgba mode expects
            # a single (N, 4) uint8 array; separate opacity not supported.
            alpha = (opacities * 255).astype(np.uint8)[:, np.newaxis]
            rgba_colors = np.concatenate([point_colors, alpha], axis=1)  # (N, 4)
            cloud["colors"] = rgba_colors
            plotter.add_points(
                cloud,
                scalars="colors",
                rgba=True,
                point_size=point_size,
                specular=1.0,
                specular_power=100,
                show_scalar_bar=False,
            )
        else:
            cloud["intensity"] = opacities
            plotter.add_points(
                cloud,
                scalars="intensity",
                opacity="opacity",
                cmap=cmap_name,
                point_size=point_size,
                specular=1.0,
                specular_power=100,
                show_scalar_bar=False,
            )

    # ── SURFACE mode ──────────────────────────────────────────────────────────
    elif render_mode == "surface":
        # Ensure uint8 and apply circular mask (mirrors sphere_fit_volume setup)
        data_u8 = data.copy()
        if data_u8.dtype != np.uint8:
            vmax_raw = data_u8.max()
            data_u8  = (data_u8.astype(np.float32) * (255.0 / vmax_raw)).astype(np.uint8)

        center = np.array([x_shape * 0.5, y_shape * 0.5])
        radius = int(x_shape * crop/2) # crop = 1 means no crop. crop =.9 means cut peripheral 10%
        circ   = circular_mask(data_u8, center.astype(int), radius)
        data_u8 = np.where(circ, data_u8, np.uint8(0))

        # Extract isosurface on raw voxel grid, then warp vertices into mm space
        mesh = _build_surface_mesh(data_u8, intensity_threshold, smooth_iterations)
        mesh = _apply_transform_to_mesh(
            mesh, y_shape, z_shape, x_shape,
            n, reference_arm_shift, imaging_range, pivot_point, scan_angle,
        )

        # Colour by Z height (depth) — swap for another scalar if preferred
        mesh["height"] = mesh.points[:, 2]

        plotter.add_mesh(
            mesh,
            scalars="height",
            cmap=cmap_name,
            opacity=surface_opacity,
            specular=1.0,
            specular_power=80,
            smooth_shading=True,
            show_scalar_bar=False,
        )

        # Expose the corrected point positions for the globe overlay below
        cart_coords = mesh.points

    # Optional anatomical globe overlay
    if globe:
        sphere_center, sphere_radius = fit_sphere(cart_coords)
        sphere_radius += 0.8            # add ~retinal+choroid thickness
        log_time(f"Globe: center={sphere_center}, radius={sphere_radius:.3f} mm")

        sphere = pv.Sphere(radius=sphere_radius, center=sphere_center,
                           theta_resolution=18, phi_resolution=18)
        z_cut  = sphere_cut(sphere_center, sphere_radius, corneal_diam)
        plane_pt = [sphere_center[0], sphere_center[1], z_cut]

        clipped_sphere = sphere.clip(normal=[0, 0, -1], origin=plane_pt)

        rad_curv_cornea = 5.2
        corneal_z  = z_cut + np.sqrt(rad_curv_cornea**2 - (corneal_diam / 2)**2)
        cornea     = pv.Sphere(radius=rad_curv_cornea,
                               center=[sphere_center[0], sphere_center[1], corneal_z],
                               theta_resolution=120, phi_resolution=120)
        clipped_cornea = cornea.clip(normal=[0, 0, 1], origin=plane_pt)

        iris_center = [sphere_center[0], sphere_center[1], z_cut]
        disc = pv.Disc(center=iris_center,
                       outer=corneal_diam / 2,
                       inner=0.6 * corneal_diam / 2,
                       c_res=60)

        plotter.add_mesh(clipped_cornea, color="lightblue", opacity=0.9,
                         specular=1.0, show_edges=False)
        plotter.add_mesh(clipped_sphere, color="white", style="wireframe",
                         line_width=1, opacity=1)
        plotter.add_mesh(disc, color="brown", opacity=0.8, show_edges=False)

        # ── Volume of clipped globe ───────────────────────────────────────
        # z_cut is the Z coordinate of the plane that removes the corneal cap.
        # The cap height h is measured from the cut plane to the nearest pole
        # of the sphere (the front pole, at sphere_center[2] - r).
        # h = z_cut - (sphere_center[2] - r)
        # Cap volume  = (pi * h^2 / 3) * (3*r - h)
        # Eye volume  = full sphere - cap
        r        = sphere_radius
        h        = z_cut - (sphere_center[2] - r)   # height of removed corneal cap
        vol_full = (4/3) * np.pi * r**3
        vol_cap  = (np.pi * h**2 / 3) * (3*r - h)
        vol_eye  = vol_full - vol_cap                # mm^3
        vol_eye_ml = vol_eye / 1000                  # mL
        log_time(f"Globe volume (excl. corneal cap): {vol_eye:.1f} mm³  ({vol_eye_ml:.3f} mL)")

    # ── Compute GIF camera orbit if needed ─────────────────────────────────────
    if save_gif or preview_gif:
        # Mirror original animateVolume: fit sphere to get a stable radius,
        # use negative z_offset so camera looks down onto the data.
        sphere_center, sphere_radius = fit_sphere(cart_coords)
        orbit_center  = list(sphere_center)
        orbit_radius  = sphere_radius * 2 * gif_zoom
        z_offset      = sphere_radius * -2 * gif_zoom * gif_elevation
        viewup        = [0, 0, -1]
        # Frame-0 camera position (start of orbit)
        cam0_x = orbit_center[0] + orbit_radius
        cam0_y = orbit_center[1]
        cam0_z = orbit_center[2] + z_offset
        frame0_cam = [(cam0_x, cam0_y, cam0_z), tuple(orbit_center), viewup]

    # ── Optional interactive preview at frame-0 camera position ─────────────────
    if preview_gif:
        log_time("renderVolume: showing preview at GIF start position …")
        plotter.camera_position = frame0_cam
        plotter.show()

    # ── Show interactively OR save orbiting GIF ──────────────────────────────
    if not save_gif and not preview_gif:
        log_time("renderVolume: showing …")
        plotter.show()
    elif save_gif:
        log_time(f"renderVolume: rendering GIF ({gif_n_frames} frames) → {gif_path} …")

        # Set initial camera position and open the window first,
        # then open_gif — this mirrors the original animateVolume approach
        # that was confirmed working.
        plotter.camera_position = frame0_cam
        plotter.show(auto_close=False, interactive_update=True)
        plotter.open_gif(gif_path)

        for i in tqdm(range(gif_n_frames), desc='Rendering GIF', unit='frame'):
            angle = i * (360.0 / gif_n_frames)
            x = orbit_center[0] + orbit_radius * np.cos(np.radians(angle))
            y = orbit_center[1] + orbit_radius * np.sin(np.radians(angle))
            z = orbit_center[2] + z_offset
            plotter.camera_position = [(x, y, z), tuple(orbit_center), viewup]
            plotter.camera.focal_point = orbit_center
            plotter.render()
            plotter.write_frame()
            plotter.update()

        plotter.close()
        log_time(f"renderVolume: GIF saved to {gif_path}")


# ─────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data = load_files()
    if data is not None:
        renderVolume(
            data,
            # ── Switch between modes here ──────────────────────────────
            render_mode="points",    # "points" or "surface"
            # ── Shared parameters ──────────────────────────────────────────
            globe=False,            # Make true to project an approximation of the sclera and anterior segment onto the data. Assumes data is foveal centered
            intensity_threshold=0.04,  # For ~2025-2026 data, 0.04 usually has good renders. For 2023-2024 data, 0.3 ish works well
            z_truncate=435,            # ~2025-2026 data, 435 for to strip high-index Z noise. May lose some useful axial range. For 2023-2024, use 0
            cmap_name="hot",     # Recommend hot, inferno or gray
            use_pseudocolor= False, # Doesn't look fantastic yet, but projects Yakub's pseudocolor on each pixel in Z axis
            imaging_range = 12, #Adjust based on camera, 2025-2026 = 12, 2023-2024 = 6
            crop = 1, #1 = no crop. Reduce to do a circle crop on data (ie lots of peripheral edge artifact)
            reference_arm_shift= 9.2, #Approximate value. Replace with XML value if available
            pivot_point= 19.2,
            # ── Point-cloud parameters (render_mode="points") ──────────────
            alpha_gamma=0.5, 
            brightness_boost=3, #2025-2026, use around 3. 2023-2024, use around 1
            point_size=1.5,
            # ── Surface parameters (render_mode="surface") ───────────────
            smooth_iterations=10,    # 0 to disable smoothing
            surface_opacity=1.0,     # 0.0–1.0
            # ── Animation parameters ───────────────────────────────────────
            save_gif=False,          # True to save GIF
            gif_path=r"C:\Users\benja\Downloads\rotation.gif",
            gif_n_frames=120,        # more frames = smoother but larger file
            gif_zoom=2.0,
            gif_elevation=0.9,       # 0=side orbit, 1=top-down orbit. 0.9 seems to work best for most of our data
        )