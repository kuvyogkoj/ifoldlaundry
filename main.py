from transformers import Sam3Model, Sam3Processor
from pathlib import Path
import torch
import numpy as np
import cv2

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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = load_sam(device)
    prompt = "clothes"

    cam = Camera(hw=True)
    cam.start()
    while True:
        try:
            color_image, depth_data = cam.get_frames()
        except RuntimeError:
            continue

        # Computation
        
        # process input
        image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        process_input(image, processor, model, prompt, device)

        # get segmentation masks from color image
        # use mask to overlay the depth_data to get localized depth
        # try to output those folds visually
        
        # Visualization
        overlay = cam.debug_visualization(color_image=color_image, depth_data=depth_data)
        
        cv2.imshow("cam", overlay)
        
        # Quit Process
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            cam.stop()
            break
            
def process_input(frame, processor, model, prompt, device) -> np.array:
    """"
    This function processes image captured from the camera and converts
    it's format into a form that is usable for our segmentation model (SAM)
    then calls 'process_output(...)' to create and image overlay
    """
    image_rgb = frame

    inputs = processor(images=image_rgb, text=prompt, return_tensors="pt").to(device)

    with torch.inference_mode(): 
        output = model(**inputs)

    target_sizes = inputs["original_sizes"].cpu().tolist()
    segments = processor.post_process_instance_segmentation(outputs=output, threshold=0.5, mask_threshold=0.3, target_sizes=target_sizes)

    output_dir = Path("saved_masks")
    output_dir.mkdir(parents=True, exist_ok=True)
    return _process_output(image_rgb, segments[0], output_dir, 0.5)

def _process_output(frame, results, output_dir, alpha) -> np.array:
    """
    This function is called by process_input. It returns a mask overlay pased on the 
    segmentations passed in. 
    """
    overlay = np.asarray(frame).astype(np.float32).copy()
    for i in range(len(results["masks"])):
        mask = results["masks"][i]

        mask_bool = mask.cpu().numpy().astype(bool)

        color = np.array(np.random.randint(0, 256, 3), dtype=np.float32)
        overlay[mask_bool] = ( (1 - alpha) * overlay[mask_bool] + alpha * color)

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    print("processed frame")
    return overlay

def load_sam(device) -> tuple[Sam3Processor, Sam3Model]:
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    model = Sam3Model.from_pretrained("facebook/sam3").to(device)
    return (processor, model)

if __name__ == "__main__":
    main()

