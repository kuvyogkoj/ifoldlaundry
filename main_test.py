
import numpy as np
import cv2
import requests
import io

from pyorbbecsdk_cam import Camera


def main() -> None:
    """
    Program opens camera and allows user to take a picture for input. That image
    will be processed to create instance segmentations of clothes. 
    Segmentation masks overlays will be returned to the user.

    PRESS C to capture
    PRESS Q to quit

    NOTE: This script currently runs on a depth camera utilizing pyorbbecsdk as a package

    SOURCES:
    camera module => https://github.com/orbbec/pyorbbecsdk/tree/v2-main/examples
                     https://github.com/orbbec/pyorbbecsdk? 
                     https://orbbec.github.io/pyorbbecsdk/                     
    """
    SERVER_URL = "http://127.0.0.1:8000/segment"

    cam = Camera(hw=True, config="point_cloud")

    depth_profile_list = cam.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    if depth_profile_list is None:
        print("No proper depth profile, cannot generate point cloud")
        return
    depth_profile = depth_profile_list.get_default_video_stream_profile()
    cam.config.enable_stream(depth_profile)
    
    cam.start()
    while True:
        try:
            color_image, depth_data = cam.get_frames()
        except RuntimeError:
            continue
        
        
        # Visualization
        overlay = cam.debug_visualization(color_image=color_image, depth_data=depth_data)
        
        cv2.imshow("cam", overlay)
        
        # Quit Process
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            cam.stop()
            break
        elif key in (ord("c"),):
            segments = _seg_request(SERVER_URL, color_frame=color_image, prompt="clothes")
            
            masks = segments["masks"]
            for i, mask in enumerate(masks):

                mask = mask.astype(bool)

                # Ensure mask corresponds to depth image
                if mask.shape != depth_data.shape:
                    raise RuntimeError("Mask and depth dimensions differ")

                # Select depth values belonging to this clothing item
                depth = depth_data[mask]

                # Remove invalid depth measurements
                valid_depth = depth[
                    np.isfinite(depth)
                    & (depth > 20)
                    & (depth < 2500)
                ]

                if valid_depth.size == 0:
                    continue

                median_depth = np.median(valid_depth)

                print(f"Clothing {i}: {median_depth:.0f} mm")

            # draw visualization

def _seg_request(url, color_frame, prompt):
    success, encoded = cv2.imencode(".png", color_frame) 

    if not success:
        raise RuntimeError("Failed to encode image")

    response = requests.post(
        url,
        files={ "image": ("frame.png", encoded.tobytes(), "image/png") },
        data={ "prompt": prompt },
        timeout=60
    )

    response.raise_for_status()

    buffer = io.BytesIO(response.content)

    with np.load(buffer, allow_pickle=False) as data:
        segments = {
            "masks": data["masks"],
            "boxes": data["boxes"],
            "scores": data["scores"]
        }

    return segments

if __name__ == "__main__":
    main()

