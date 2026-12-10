from transformers import Sam3Model, Sam3Processor
from pathlib import Path
import torch
import numpy as np
import cv2
from PIL import Image
from pyorbbecsdk_cam import Camera
import io
import requests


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
    global save_index
    SERVER_URL = "http://127.0.0.1:8000/segment"
    prompt = "pants"

    cam = Camera(hw=True)
    cam.start()
    while True:
        try:
            color_image, depth_data, _ = cam.get_frames()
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
            # captures objects and saves them in addition to returning an overlay
            process_input(SERVER_URL, color_image, prompt)



def process_input(url ,color_frame, prompt):
    """"
    This function processes image captured from the camera and converts
    it's format into a form that is usable for our segmentation model (SAM)
    then calls 'process_output(...)' to create and image overlay
    """


    output_dir = Path(f"saved_masks/{prompt}_masks")
    output_dir.mkdir(parents=True, exist_ok=True)
    segment = _seg_request(url, color_frame=color_frame, prompt=prompt)
    _process_output(color_frame, segment, prompt, output_dir)

def _process_output(color_frame, segment, prompt, output_dir):
    """
    This function is called by process_input. It returns a mask overlay pased on the 
    segmentations passed in. 
    """
    global save_index
    existing_files = list(output_dir.glob("*.png"))
    save_index = len(existing_files)

    for i in range(len(segment["masks"])):
        file_path = output_dir / f"{prompt}_{save_index:04d}.png"

        mask = segment["masks"][i]
        mask_bool = mask.astype(bool)

        mask_array = color_frame.copy()
        mask_array[~mask_bool] = 0
        ys, xs = np.where(mask_bool)

        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()

        cropped_array = mask_array[y1:y2 + 1, x1:x2 + 1]

        mask_image = Image.fromarray(cropped_array)
        mask_image.save(file_path, "PNG")
        print(f"Saved instance{i} at {file_path}")
        save_index += 1

    print("processed frame")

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

def load_sam(device) -> tuple[Sam3Processor, Sam3Model]:
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    model = Sam3Model.from_pretrained("facebook/sam3").to(device)
    return (processor, model)

if __name__ == "__main__":
    main()

