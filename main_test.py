
import numpy as np
import cv2
import requests
import io

from pyorbbecsdk_cam import Camera
import point_cloud_visualizer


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

    cam = Camera(hw=True, config_type="point_cloud")
    viewer = point_cloud_visualizer.PointCloudVisualizer()
    
    cam.start()

    while True:
        try:
            color_image, depth_data, aligned_frame_set = cam.get_frames()
        except RuntimeError:
            continue
        
        
        # Visualization
        overlay = cam.visualize_2d(color_image=color_image, depth_data=depth_data)
        
        cv2.imshow("cam", overlay)
        
        # Quit Process
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            cam.stop()
            break
        elif key in (ord("c"),):
            segments = _seg_request(SERVER_URL, color_frame=color_image, prompt="clothes")
            masks = segments["masks"]

            union_xyz, union_rgb, clothing_instances = point_cloud_visualizer.process_masks(masks, aligned_frame_set)
            
            if union_xyz is None or union_rgb is None:
                print("union_xyz and union_rgb not found.")
                print(f"\nunion_xyz -> {union_xyz}\nunion_rgb -> {union_rgb}")
                continue

            if not viewer.update(union_xyz, union_rgb):
                break

          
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

