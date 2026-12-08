# ******************************************************************************
#  Dependencies: numpy, opencv-python, utils.py
#
#  Device requirement: All
# ******************************************************************************


import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from utils import frame_to_bgr_image, is_dabai_a_series_device

from pyorbbecsdk import OBAlignMode  # type: ignore
from pyorbbecsdk import (
    AlignFilter,
    Config,
    Context,
    OBFormat,
    OBFrameAggregateOutputMode,
    OBSensorType,
    OBStreamType,
    Pipeline,
    UnDistortionFilter,
    OBError,
    PointCloudFilter,
    save_point_cloud_to_ply,
)
import open3d as o3d

# --- Configuration Constants ---
MIN_DEPTH = 20  # Minimum valid depth distance in mm
MAX_DEPTH = 10000  # Maximum valid depth distance in mm

class Camera:
    """
    Usage:
        run: start() -> get_frames() -> (process the returned frames) -> stop()

        debug_visualization() provides an overlay they you can display with cv2
    """
    def __init__(self, hw, config_type="default"):
        """
        config: "default", "point_cloud"
        """
        # Initialize Pipeline, Config, and alignment settings
        if not self._cam_exist():
            raise RuntimeError("Device Not Found! Please connect an Orbbec camera and try again.")

        self.hw = hw

        self.pipeline = Pipeline()

        self.color_undistort = None
        # 
        self.config = self._setup_config(self.pipeline, config_type=config_type)

        self.viewer = PointCloudVisualizer()

    def start(self):
        try:
            self.pipeline.start(self.config)
        except Exception as e:
            raise RuntimeError(f"Pipeline start error: {e}") from e

        # -- Color undistortion for Dabai A series --
        # After start so the device pipeline is ready; checked by VID/PID.
        try:
            dev_info = self.pipeline.get_device().get_device_info()
            if is_dabai_a_series_device(dev_info.get_vid(), dev_info.get_pid()):
                self.color_undistort = UnDistortionFilter(OBStreamType.COLOR_STREAM)
                print("Dabai A series detected: enabled color undistortion")
        except Exception as e:
            raise RuntimeError(f"Color undistortion initialization failed: {e}") from e
        
    def get_frames(self):
        """
            1) Capture RGB and depth frames
            2) Perform D2C alignment
            3) Convert frames into NumPy arrays

            returns: color_image (numpy.ndarray in BGR format), depth_data (numpy.ndarray)
        """

        # Capture RGB and depth frames
        try:
            frame_set = self.pipeline.wait_for_frames(1000)
        except Exception as e:
            raise RuntimeError(f"Failed to retrieve frame set: {e}") from e

        if frame_set is None:
            raise RuntimeError("Failed to retrieve frames")
        
        # Aligns and retrieve color_frame (ColorFrame) and depth_frame (DepthFrame) and the aligned frame set
        color_frame, depth_frame, aligned_frame_set = self._get_color_depth_frame(frame_set)
        
        # -- Convert color frame --
        color_image = frame_to_bgr_image(color_frame)
        if color_image is None:
            raise RuntimeError("Failed to convert color_frame to BGR")

        # -- Convert depth frame --
        try:
            depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(
                (depth_frame.get_height(), depth_frame.get_width())
            )
        except ValueError as e:
            raise RuntimeError("Unable to retrieve depth_data") from e

        depth_data = depth_data.astype(np.float32) * depth_frame.get_depth_scale()

        if color_image.shape[:2] != depth_data.shape:
            raise RuntimeError("RGB and depth dimensions do not match.")

        return color_image, depth_data, aligned_frame_set

    def create_point_cloud(self, aligned_frame_set):
        """
        return xyz coordinate, rgb points and point_cloud_frame for visualization """
        self.point_cloud_filter = PointCloudFilter()

        point_format = OBFormat.RGB_POINT
        self.point_cloud_filter.set_create_point_format(point_format)

        point_cloud_frame = self.point_cloud_filter.process(aligned_frame_set)
        if point_cloud_frame is None:
            raise RuntimeError("Failed to create point cloud")

        points_frame = point_cloud_frame.as_points_frame()

        xyz, rgb = _extract_xyz_rgb(points_frame)

        return xyz, rgb, point_cloud_frame
    
    def visualize_2d(self, color_image, depth_data):
        """
        Provides an overlay to visualize with opencv imshow()

        Must use get frames first to get color and depth values to display visualization

        returns: overlay
        """
        if self.hw:
            depth_data = np.clip(depth_data, MIN_DEPTH, MAX_DEPTH)
        else:
            depth_data = np.where((depth_data > MIN_DEPTH) & (depth_data < MAX_DEPTH), depth_data, 0)

        # Normalize for visualization
        depth_image = cv2.normalize(depth_data, None, 0, 255, cv2.NORM_MINMAX)
        depth_image = cv2.applyColorMap(depth_image.astype(np.uint8), cv2.COLORMAP_JET)

        # Resize depth to match color dimensions (needed when HW D2C is disabled)
        h, w = color_image.shape[:2]
        if depth_image.shape[:2] != (h, w):
            depth_image = cv2.resize(depth_image, (w, h), interpolation=cv2.INTER_NEAREST)

        # -- Blend and display --
        blend_alpha = self.alpha if self.hw else 0.5
        overlay = cv2.addWeighted(color_image, 1 - blend_alpha, depth_image, blend_alpha, 0)

        return overlay

    def stop(self):
        """
        Stops the pipeline
        """
        self.pipeline.stop()

    # Helper Functions
    def _cam_exist(self) -> bool:
        """
        Checks if a compatible camera is avaliable to use
        """
        ctx = Context()
        device_list = ctx.query_devices()
        if device_list.get_count() == 0:
            print("Device Not Found! Please connect an Orbbec camera and try again.")
            return False
        return True

    
    def _setup_config(self, pipeline: Pipeline, config_type: str):
        """
        Configures, Software or Hardware, alignment between RGB and Depth streams

        Uses hardware D2C alignment when enabled 
        Otherwise, configure to software D2C alignmemnt

        Attributes initialized:
            self.alpha (float): Depth overlay transparency, initially 0.5
            self.hw_d2c_undist_configured (bool): Whether hardware D2C
                color undistortion has been configured
        """
        # ------------------------------------------------------------------
        # Stream setup — differs between SW and HW mode
        # 
        # enables frame sync
        # ------------------------------------------------------------------
        if self.hw:
            # ---- Hardware D2C mode ----
            try:
                pipeline.enable_frame_sync()
            except Exception as e:
                print(f"Frame sync warning: {e}")

            config = get_hw_stream_config(pipeline)
            if config is None:
                raise RuntimeError("ERROR: Hardware D2C is not supported on this device. Try without --hw.")

            self.alpha = 0.5

            # Color undistortion for Dabai A series (HW D2C mode only)
            self.hw_d2c_undist_configured = False

        else:
            # ---- Software AlignFilter mode ----
            config = Config()

            try:
                profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
                color_profile = profile_list.get_video_stream_profile(0, 0, OBFormat.RGB, 0)
                config.enable_stream(color_profile)

                profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
                depth_profile = profile_list.get_default_video_stream_profile()
                config.enable_stream(depth_profile)

                config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
            except Exception as e:
                raise RuntimeError(f"Stream configuration error: {e}") from e

            self.align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)

        return config

    def _get_color_depth_frame(self, frame_set):
        """
        Aligns the color and depth frame to D2C and undistorts the frame if distortion
        is present

        """
        # Hardware D2C color undistortion (DaBai A only)
        if self.hw: 
            if self.color_undistort:
                if not self.hw_d2c_undist_configured:
                    raw_depth = frame_set.get_depth_frame()

                    if raw_depth:
                        prof = raw_depth.get_stream_profile()
                        intrinsic = prof.get_intrinsic()

                        self.color_undistort.set_new_camera_matrix(intrinsic)
                        self.hw_d2c_undist_configured = True

                if self.hw_d2c_undist_configured:
                    frame_set = self.color_undistort.process(frame_set)
                    
            aligned_frame_set = frame_set
            if aligned_frame_set is None:
                raise RuntimeError("Tried align frame (D2C) but returned Frame returned None")
            
        # -- Color undistortion & alignment (SW mode) --
        else:
            # Undistort Dabai A color first (before alignment)
            if self.color_undistort:
                frame_set = self.color_undistort.process(frame_set)
                if frame_set is None:
                    raise RuntimeError("Tried to undistort frame but Frame returned None")

            # Align the color and depth frames
            aligned_frame_set = self.align_filter.process(frame_set)
            if aligned_frame_set is None:
                raise RuntimeError("Tried align frame (D2C) but returned Frame returned None")
            
        # Extract the aligned color and depth farmes
        color_frame = aligned_frame_set.get_color_frame()
        depth_frame = aligned_frame_set.get_depth_frame()

        if not (color_frame and depth_frame):
            raise RuntimeError("Color or Depth frame not found after alignment")
        
        return color_frame, depth_frame, aligned_frame_set

# ---------------------------------------------------------------------------
# Hardware D2C helpers (used only with --hw)
# ---------------------------------------------------------------------------

def get_hw_stream_config(pipeline: Pipeline):
    """
    Build a Config that enables hardware D2C alignment.

    Iterates color profiles until it finds one with RGB format and a matching
    hardware-aligned depth profile, then sets OBAlignMode.HW_MODE.
    Returns a Config on success, or None if hardware D2C is not supported.
    """
    config = Config()
    try:
        profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        for i in range(len(profile_list)):
            color_profile = profile_list[i]
            if color_profile.get_format() != OBFormat.RGB:
                continue
            hw_depth_list = pipeline.get_d2c_depth_profile_list(color_profile, OBAlignMode.HW_MODE)
            if len(hw_depth_list) == 0:
                continue
            config.enable_stream(hw_depth_list[0])
            config.enable_stream(color_profile)
            config.set_align_mode(OBAlignMode.HW_MODE)
            return config
    except Exception as e:
        print(f"HW D2C config error: {e}")
    return None

# ---------------------------------------------------------------------------
# Point cloud data extraction helpers
# ---------------------------------------------------------------------------

def _extract_xyz_rgb(points_frame):
    """Extract Nx3 positions and Nx3 colours from an RGB_POINT-format PointsFrame."""
    # OBColorPoint: float x, y, z, r, g, b  (6 × float32 = 24 bytes per point)
    data = np.frombuffer(points_frame.get_data(), dtype=np.float32)
    n = data.size // 6
    data = data.reshape(n, 6)
    xyz = data[:, 0:3]
    rgb = data[:, 3:6] / 255.0  # SDK stores 0-255 as float → normalise
    rgb = np.clip(rgb, 0.0, 1.0)
    return xyz, rgb

class PointCloudVisualizer:
    """Non-blocking Open3D point cloud viewer refreshed every frame."""

    # Colour modes
    MODE_RGB = 0
    MODE_DEPTH = 1
    MODE_NAMES = {MODE_RGB: "RGB Colour", MODE_DEPTH: "Depth Colourmap"}

    def __init__(self, window_name="Orbbec Point Cloud", width=1280, height=720):
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window(window_name=window_name, width=width, height=height)

        # Register key callbacks
        self.vis.register_key_callback(ord("C"), self._on_toggle_color)
        self.vis.register_key_callback(ord("S"), self._on_save)

        # Render options
        opt = self.vis.get_render_option()
        opt.background_color = np.array([0.1, 0.1, 0.1])
        opt.point_size = 2.0

        self.pcd = o3d.geometry.PointCloud()
        self._geometry_added = False
        self._frame_count = 0

        # Colour mode state
        self._color_mode = self.MODE_RGB
        self._last_xyz = None
        self._last_rgb = None
        self._save_requested = False

        # Create scene reference geometry (3D grid, depth ticks, camera marker, axes)
        self._grid = _create_3d_grid(
            x_range=(-1500, 1500),
            y_range=(-1000, 1000),
            z_range=(-500, 3000),
            step_mm=500,
        )
        self._ticks = _create_depth_ticks(z_range=(-500, 3000), step_mm=500, x_offset=1550)
        self._camera = _create_camera_marker()
        self._axes = _create_origin_axes(length_mm=300)

    # --- Key callbacks ---
    def _on_toggle_color(self, vis):
        if self._color_mode == self.MODE_RGB:
            self._color_mode = self.MODE_DEPTH
        else:
            self._color_mode = self.MODE_RGB
        print(f"[Viewer] Colour mode → {self.MODE_NAMES[self._color_mode]}")
        # Re-apply colour immediately
        if self._last_xyz is not None:
            self._apply_colors()
            self.vis.update_geometry(self.pcd)
        return False

    def _on_save(self, vis):
        self._save_requested = True
        return False

    @property
    def save_requested(self):
        """Check and reset the save flag (set by 'S' key)."""
        if self._save_requested:
            self._save_requested = False
            return True
        return False

    # --- Colour application ---
    def _apply_colors(self):
        xyz = self._last_xyz
        rgb = self._last_rgb
        if self._color_mode == self.MODE_RGB and rgb is not None:
            self.pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
        else:
            # Depth colourmap based on Z
            cmap = _depth_colormap(xyz[:, 2])
            self.pcd.colors = o3d.utility.Vector3dVector(cmap.astype(np.float64))

    def update(self, xyz, rgb=None):
        """Push a new set of points (and optional colours) to the viewer."""
        # Filter out invalid (0,0,0) points
        mask = ~np.all(xyz == 0, axis=1)
        xyz = xyz[mask]
        if rgb is not None:
            rgb = rgb[mask]

        if xyz.shape[0] == 0:
            return True

        # Keep coordinates in mm (no scaling)
        self._last_xyz = xyz
        self._last_rgb = rgb

        self.pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
        self._apply_colors()

        if not self._geometry_added:
            self.vis.add_geometry(self.pcd)
            self.vis.add_geometry(self._grid)
            self.vis.add_geometry(self._ticks)
            self.vis.add_geometry(self._camera)
            self.vis.add_geometry(self._axes)
            self._geometry_added = True
            # Set a nice initial viewpoint — slightly above and to the side
            ctr = self.vis.get_view_control()
            # Camera at centre, looking towards the corner (right-below-far)
            ctr.set_front([-0.3, -0.3, -0.9])
            ctr.set_up([0, -1, 0])
            ctr.set_lookat([500, 300, 1250])  # centre of corner region
            ctr.set_zoom(0.25)
        else:
            self.vis.update_geometry(self.pcd)

        self._frame_count += 1
        alive = self.vis.poll_events()
        self.vis.update_renderer()
        return alive

    def destroy(self):
        self.vis.destroy_window()

def _depth_colormap(z_values):
    """Map Z depth (mm) to a rainbow colour (red=near, blue=far)."""
    valid = z_values[z_values > 0]
    if valid.size == 0:
        return np.zeros((z_values.shape[0], 3))
    z_min, z_max = valid.min(), valid.max()
    span = z_max - z_min
    if span < 1e-3:
        span = 1.0
    # Normalise 0–1
    t = np.clip((z_values - z_min) / span, 0.0, 1.0)
    # HSV-style rainbow: hue goes 0 (red/near) → 0.66 (blue/far)
    hue = t * 0.66
    r = np.clip(np.abs(hue * 6.0 - 3.0) - 1.0, 0, 1)
    g = np.clip(2.0 - np.abs(hue * 6.0 - 2.0), 0, 1)
    b = np.clip(2.0 - np.abs(hue * 6.0 - 4.0), 0, 1)
    colors = np.stack([r, g, b], axis=1)
    # Mark z==0 (invalid) as dark grey
    colors[z_values <= 0] = [0.15, 0.15, 0.15]
    return colors


# ---------------------------------------------------------------------------
# Scene helper: grid floor + camera frustum + axis
# ---------------------------------------------------------------------------


def _create_3d_grid(x_range=(-1500, 1500), y_range=(-1000, 1000), z_range=(-500, 3000), step_mm=500):
    """
    Create a corner-style 3-plane grid (like a room corner):
      - Floor    (XZ plane at Y = y_max, i.e. below)
      - Back wall (XY plane at Z = z_max, i.e. far end)
      - Right wall (YZ plane at X = x_max, i.e. right side)

    The three planes meet at a right-angle corner ahead of the camera.
    The camera (at origin) sits roughly at the centre of the grid volume,
    looking towards the corner.
    All values in mm.
    """
    points, lines, colors = [], [], []
    idx = 0

    xs = np.arange(x_range[0], x_range[1] + step_mm * 0.5, step_mm)
    ys = np.arange(y_range[0], y_range[1] + step_mm * 0.5, step_mm)
    zs = np.arange(z_range[0], z_range[1] + step_mm * 0.5, step_mm)

    x0, x1 = x_range
    y0, y1 = y_range
    z0, z1 = z_range

    c_floor = [0.25, 0.25, 0.30]  # slightly blue-ish
    c_back = [0.25, 0.30, 0.25]  # slightly green-ish
    c_right = [0.30, 0.25, 0.25]  # slightly red-ish
    c_edge = [0.45, 0.45, 0.45]  # brighter for the 3 shared edges

    def _add(p0, p1, c):
        nonlocal idx
        points.append(p0)
        points.append(p1)
        lines.append([idx, idx + 1])
        idx += 2
        colors.append(c)

    # ── Floor (XZ plane, Y = y1) ──
    for x in xs:  # lines ∥ Z
        _add([x, y1, z0], [x, y1, z1], c_floor)
    for z in zs:  # lines ∥ X
        _add([x0, y1, z], [x1, y1, z], c_floor)

    # ── Back wall (XY plane, Z = z1) ──
    for x in xs:  # lines ∥ Y
        _add([x, y0, z1], [x, y1, z1], c_back)
    for y in ys:  # lines ∥ X
        _add([x0, y, z1], [x1, y, z1], c_back)

    # ── Right wall (YZ plane, X = x1) ──
    for y in ys:  # lines ∥ Z
        _add([x1, y, z0], [x1, y, z1], c_right)
    for z in zs:  # lines ∥ Y
        _add([x1, y0, z], [x1, y1, z], c_right)

    # ── Highlight the 3 shared corner edges ──
    _add([x1, y1, z0], [x1, y1, z1], c_edge)  # floor ∩ right (∥ Z)
    _add([x1, y0, z1], [x1, y1, z1], c_edge)  # right ∩ back  (∥ Y)
    _add([x0, y1, z1], [x1, y1, z1], c_edge)  # floor ∩ back  (∥ X)

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(points))
    ls.lines = o3d.utility.Vector2iVector(np.array(lines))
    ls.colors = o3d.utility.Vector3dVector(np.array(colors))
    return ls


def _create_depth_ticks(z_range=(0, 3000), step_mm=500, x_offset=1050):
    """
    Create small '+' shaped tick marks along the Z axis with depth labels.
    Returns a LineSet for the tick geometry (text labels are not supported
    in the non-blocking Visualizer, but the ticks still convey spacing).
    """
    points, lines = [], []
    idx = 0
    tick_half = 30  # mm half-length of a tick mark
    for z in np.arange(z_range[0], z_range[1] + step_mm * 0.5, step_mm):
        # Horizontal tick on the right edge
        points.append([x_offset - tick_half, 0, z])
        points.append([x_offset + tick_half, 0, z])
        lines.append([idx, idx + 1])
        idx += 2
        # Vertical tick
        points.append([x_offset, -tick_half, z])
        points.append([x_offset, tick_half, z])
        lines.append([idx, idx + 1])
        idx += 2
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(points))
    ls.lines = o3d.utility.Vector2iVector(np.array(lines))
    ls.paint_uniform_color([0.55, 0.55, 0.3])  # yellowish
    return ls


def _create_camera_marker():
    """
    Create a small camera frustum wireframe at the origin, indicating where the
    camera is located. The frustum opens along +Z (the camera looks at +Z).
    All units in mm.
    """
    # Camera body as a simple pyramid frustum
    fw, fh, fd = 60, 40, 80  # frustum half-width, half-height, depth (mm)
    pts = [
        [0, 0, 0],  # 0  camera centre (origin)
        [-fw, -fh, fd],  # 1  top-left  (far plane)
        [fw, -fh, fd],  # 2  top-right
        [fw, fh, fd],  # 3  bottom-right
        [-fw, fh, fd],  # 4  bottom-left
    ]
    edges = [
        [0, 1],
        [0, 2],
        [0, 3],
        [0, 4],  # rays from origin → corners
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 1],  # far-plane rectangle
    ]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(pts, dtype=np.float64))
    ls.lines = o3d.utility.Vector2iVector(np.array(edges))
    ls.paint_uniform_color([0.0, 1.0, 0.0])  # green
    return ls


def _create_origin_axes(length_mm=300):
    """Create XYZ axis lines at the camera origin (R=X, G=Y, B=Z) in mm."""
    pts = [
        [0, 0, 0],
        [length_mm, 0, 0],
        [0, 0, 0],
        [0, length_mm, 0],
        [0, 0, 0],
        [0, 0, length_mm],
    ]
    edges = [[0, 1], [2, 3], [4, 5]]
    colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(pts, dtype=np.float64))
    ls.lines = o3d.utility.Vector2iVector(np.array(edges))
    ls.colors = o3d.utility.Vector3dVector(np.array(colors, dtype=np.float64))
    return ls