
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

    cam = Camera(hw=True, config_type="point_cloud")
    cam.start()

    save_index = 0
    running = True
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
            masks = segments["masks"].astype(bool)

            xyz, rgb, point_cloud_frame = cam.create_point_cloud(aligned_frame_set)

            h, w = masks.shape[1:]

            if xyz.shape[0] != h * w:
                raise RuntimeError("point mismatch")
            
            xyz_image = xyz.reshape(h, w, 3)
            rgb_image = rgb.reshape(h, w, 3)


            # ALL CLOTHING TOGETHER -- only for visualization
            union_mask = np.any(masks, axis=0)

            all_clothing_xyz = xyz_image[union_mask]
            all_clothing_rgb = rgb_image[union_mask]
            if cam.viewer is not None:
                alive = cam.viewer.update(all_clothing_xyz, all_clothing_rgb)
            if not alive:
                break

            # retrieve mask info
            clothing_instances = []

            for i, mask in enumerate(masks):

                mask = mask.astype(bool)

                # Ensure mask corresponds to depth image



                # 
                clothing_xyz = xyz_image[mask]
                clothing_rgb = rgb_image[mask]

                clothing_instances.append({
                    "mask": mask,
                    "xyz": clothing_xyz,
                    "rgb": clothing_rgb
                })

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

