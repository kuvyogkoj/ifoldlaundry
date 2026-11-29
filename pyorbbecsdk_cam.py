# ******************************************************************************
#  pyorbbecsdk Beginner Example 03 — Color and Depth Aligned Streams
#
#  What you will learn:
#    1. How to enable color and depth streams simultaneously
#    2. How to use software AlignFilter to project depth into the color camera view
#    3. How to enable hardware D2C alignment via pipeline config (--hw flag)
#    4. How to convert raw uint16 depth data to a color-mapped overlay
#    5. How to blend aligned depth and color for visual verification
#
#  Keyboard (software mode, default):
#    T       — Toggle align direction: Depth→Color (D2C) ↔ Color→Depth (C2D)
#    F       — Toggle hardware frame synchronization ON / OFF
#    Q / ESC — Quit
#
#  Keyboard (hardware D2C mode, --hw):
#    T       — Toggle hardware D2C ON / OFF
#    + / -   — Adjust depth overlay transparency
#    Q / ESC — Quit
#
#  Dependencies: numpy, opencv-python, utils.py
#
#  Device requirement: All
#
#  Run:
#    python examples/beginner/03_color_and_depth_aligned.py          # software align (default)
#    python examples/beginner/03_color_and_depth_aligned.py --hw     # hardware D2C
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
)

# --- Configuration Constants ---
ESC_KEY = 27
MIN_DEPTH = 20  # Minimum valid depth distance in mm
MAX_DEPTH = 10000  # Maximum valid depth distance in mm

class Camera:
    def __init__(self, hw):
        # Initialize Pipeline, Config, and alignment settings
        assert(self._cam_exist(), "Device Not Found! Please connect an Orbbec camera and try again.")

        self.hw = hw

        self.pipeline = Pipeline()

        self.color_undistort = None
        self.config = self._setup_config(self.pipeline)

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
            raise RuntimeError(f"Pipeline start error: {e}") from e
        
    def get_frames(self):
        """
            1) Capture RGB and depth frames
            2) Perform D2C alignment
            3) Convert frames into NumPy arrays
        """


        # Capture RGB and depth frames
        frames = self._get_frameset()
        if frames == None:
            raise RuntimeError("Failed to retrieve frames")
        
        # Aligns and retrieve color_frame (ColorFrame) and depth_frame (DepthFrame)
        color_frame, depth_frame = self._get_color_depth_frame(frames)
        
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

        return color_image, depth_data

    def debug_visualization(self, color_image, depth_data):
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
        self.pipeline.stop()

    # Helper Functions
    def _cam_exist(self) -> bool:
        ctx = Context()
        device_list = ctx.query_devices()
        if device_list.get_count() == 0:
            print("Device Not Found! Please connect an Orbbec camera and try again.")
            return False
        return True

    
    def _setup_config(self, pipeline: Pipeline):
        """
        Configures, Software or Hardware, alignment between RGB and Depth streams

        Uses hardware D2C alignment when enabled 
        Otherwise, configure to software D2C alignmemnt

        Attributes initialized:
            self.enable_hw_d2c (bool): Whether hardware D2C alignment is active
            self.alpha (float): Depth overlay transparency, initially 0.5
            self.alpha_step (float): Transparency adjustment increment, 0.1
            self.hw_d2c_undist_configured (bool): Whether hardware D2C
                color undistortion has been configured
            self.align_mode (int): Alignment direction
                0 = Depth-to-Color, 1 = Color-to-Depth
            self.enable_sync (bool): Whether frame synchronization is enabled
            self.align_filter (AlignFilter): Software alignment filter targeting
                the RGB stream
        """
        # ------------------------------------------------------------------
        # Stream setup — differs between SW and HW mode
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

            self.enable_hw_d2c = True
            self.alpha = 0.5
            self.alpha_step = 0.1

            # Color undistortion for Dabai A series (HW D2C mode only)
            self.hw_d2c_undist_configured = False

        else:
            # ---- Software AlignFilter mode ----
            config = Config()
            self.align_mode = 0  # 0 = D2C, 1 = C2D
            self.enable_sync = False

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

    def _get_frameset(self):
        try:
            frames = self.pipeline.wait_for_frames(1000)
            if not frames:
                return None

            # Hardware D2C color undistortion (DaBai A only)
            if self.hw and self.color_undistort:
                if not self.hw_d2c_undist_configured:
                    raw_depth = frames.get_depth_frame()

                    if raw_depth:
                        prof = raw_depth.get_stream_profile()
                        intrinsic = prof.get_intrinsic()

                        self.color_undistort.set_new_camera_matrix(intrinsic)
                        self.hw_d2c_undist_configured = True

                if self.hw_d2c_undist_configured:
                    result = self.color_undistort.process(frames)

                    if not result:
                        return None
                    frames = result

            return frames
        except Exception:
            print("Exception occured in get_frameset(self)")
            return None
  
    def _get_color_depth_frame(self, frames):
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        assert(color_frame and depth_frame, "Color or Depth frame not found")

        # -- Color undistortion & alignment (SW mode) --
        if not self.hw:
            # Undistort Dabai A color first (before alignment)
            if self.color_undistort:
                frames = self.color_undistort.process(frames)
                if frames == None:
                    raise RuntimeError("Tried to undistort frame but Frame returned None")
                    
            frames = self.align_filter.process(frames)
            if frames == None:
                raise RuntimeError("Tried align frame (D2C) but returned Frame returned None")
            
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not (color_frame and depth_frame):
                raise RuntimeError("Color or Depth frame not found after alignment")
            
        return color_frame, depth_frame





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
# Main
# ---------------------------------------------------------------------------


def main():


    # ------------------------------------------------------------------
    # Start pipeline
    # ------------------------------------------------------------------
    try:
        pipeline.start(config)
    except Exception as e:
        print(f"Pipeline start error: {e}")
        return

    # -- Color undistortion for Dabai A series --
    # After start so the device pipeline is ready; checked by VID/PID.
    try:
        dev_info = pipeline.get_device().get_device_info()
        if is_dabai_a_series_device(dev_info.get_vid(), dev_info.get_pid()):
            color_undistort = UnDistortionFilter(OBStreamType.COLOR_STREAM)
            print("Dabai A series detected: enabled color undistortion")
    except Exception as e:
        print(f"Color undistortion setup warning: {e}")

    # ------------------------------------------------------------------
    # Frame loop
    # ------------------------------------------------------------------
    while True:
        try:
            frames = pipeline.wait_for_frames(1000)
            if not frames:
                continue

            # -- Color undistortion (HW D2C mode, Dabai A only) --
            if args.hw and color_undistort and enable_hw_d2c:
                if not hw_d2c_undist_configured:
                    raw_depth = frames.get_depth_frame()
                    if raw_depth:
                        prof = raw_depth.get_stream_profile()
                        intrinsic = prof.get_intrinsic()
                        color_undistort.set_new_camera_matrix(intrinsic)
                        hw_d2c_undist_configured = True
                if hw_d2c_undist_configured:
                    result = color_undistort.process(frames)
                    if result:
                        frames = result

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            # -- Color undistortion & alignment (SW mode) --
            if not args.hw:
                # Undistort Dabai A color first (before alignment)
                if color_undistort:
                    frames = color_undistort.process(frames)
                    if not frames:
                        continue

                frames = align_filter.process(frames)
                if not frames:
                    continue
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue

            # -- Convert color frame --
            color_image = frame_to_bgr_image(color_frame)
            if color_image is None:
                continue

            # -- Convert depth frame --
            try:
                depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(
                    (depth_frame.get_height(), depth_frame.get_width())
                )
            except ValueError:
                continue

            depth_data = depth_data.astype(np.float32) * depth_frame.get_depth_scale()

            if args.hw:
                depth_data = np.clip(depth_data, MIN_DEPTH, MAX_DEPTH)
            else:
                depth_data = np.where((depth_data > MIN_DEPTH) & (depth_data < MAX_DEPTH), depth_data, 0)

            depth_image = cv2.normalize(depth_data, None, 0, 255, cv2.NORM_MINMAX)
            depth_image = cv2.applyColorMap(depth_image.astype(np.uint8), cv2.COLORMAP_JET)

            # Resize depth to match color dimensions (needed when HW D2C is disabled)
            h, w = color_image.shape[:2]
            if depth_image.shape[:2] != (h, w):
                depth_image = cv2.resize(depth_image, (w, h), interpolation=cv2.INTER_NEAREST)

            # -- Blend and display --
            blend_alpha = alpha if args.hw else 0.5
            overlay = cv2.addWeighted(color_image, 1 - blend_alpha, depth_image, blend_alpha, 0)
####################################################################################################
            # Get the center pixel and its ORIGINAL depth measurement
            height, width = depth_data.shape
            cy, cx = height // 2, width // 2

            center_dist = depth_data[cy, cx]

            # Check whether the original measurement is valid
            in_range = (
                np.isfinite(center_dist)
                and MIN_DEPTH <= center_dist <= MAX_DEPTH
            )

            dist_label = f"{center_dist:.0f} mm" if in_range else "out of range"

            # Create a separate array for visualization
            if args.hw:
                depth_visual = np.clip(depth_data, MIN_DEPTH, MAX_DEPTH)
            else:
                depth_visual = np.where(
                    (depth_data > MIN_DEPTH) & (depth_data < MAX_DEPTH),
                    depth_data,
                    0
                )

            # Normalize for visualization
            depth_image = cv2.normalize(
                depth_visual,
                None,
                0,
                255,
                cv2.NORM_MINMAX
            )

            depth_image = cv2.applyColorMap(
                depth_image.astype(np.uint8),
                cv2.COLORMAP_JET
            )

            # Center of displayed overlay
            display_h, display_w = overlay.shape[:2]
            display_cx = display_w // 2
            display_cy = display_h // 2

            cv2.circle(overlay, (display_cx, display_cy), 5, (255, 255, 255), -1)

            cv2.putText(
                overlay,
                dist_label,
                (display_cx + 8, display_cy + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
####################################################################################################
            # Status text
            if args.hw:
                status = f"HW D2C: {'ON' if enable_hw_d2c else 'OFF'}  alpha={blend_alpha:.1f}"
            else:
                mode_str = "D2C (Depth To Color)" if align_mode == 0 else "C2D (Color To Depth)"
                sync_str = "Sync: ON" if enable_sync else "Sync: OFF"
                status = f"{mode_str} | {sync_str}"

            cv2.putText(
                overlay,
                status,
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.imshow(window_name, overlay)

            # -- Keyboard input --
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ESC_KEY):
                break

            if args.hw:
                if key in (ord("t"), ord("T")):
                    enable_hw_d2c = not enable_hw_d2c
                    switch_hw_d2c(pipeline, config, enable_hw_d2c)
                    hw_d2c_undist_configured = False
                elif key in (ord("+"), ord("=")):
                    alpha = min(1.0, alpha + alpha_step)
                    print(f"Alpha: {alpha:.2f}")
                elif key in (ord("-"), ord("_")):
                    alpha = max(0.0, alpha - alpha_step)
                    print(f"Alpha: {alpha:.2f}")
            else:
                if key in (ord("t"), ord("T")):
                    align_mode = (align_mode + 1) % 2
                    if align_mode == 0:
                        align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
                        print("Mode: Depth To Color")
                    else:
                        align_filter = AlignFilter(align_to_stream=OBStreamType.DEPTH_STREAM)
                        print("Mode: Color To Depth")
                elif key in (ord("f"), ord("F")):
                    enable_sync = not enable_sync
                    if enable_sync:
                        pipeline.enable_frame_sync()
                        print("Frame sync: ON")
                    else:
                        pipeline.disable_frame_sync()
                        print("Frame sync: OFF")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Runtime error: {e}")
            continue

    cv2.destroyAllWindows()
    pipeline.stop()


if __name__ == "__main__":
    main()