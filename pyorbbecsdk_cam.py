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
    PointCloudFilter
)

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
        self.config = self._setup_config(self.pipeline, config_type=config_type)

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

    def debug_visualization(self, color_image, depth_data):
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

        # changes configurations to enable point_cloud generation

        if (config_type == "point_cloud"):
                # ----- Build filter pipeline -----
            self.point_cloud_filter = PointCloudFilter()

            point_format = OBFormat.RGB_POINT
            self.point_cloud_filter.set_create_point_format(point_format)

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
