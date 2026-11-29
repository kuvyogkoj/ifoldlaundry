from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from transformers import Sam3Model, Sam3Processor
from PIL import Image

import uvicorn
import torch
import numpy as np
import cv2
import io

app = FastAPI()

# Load SAM 3 once when the server starts
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = Sam3Processor.from_pretrained("facebook/sam3")
model = Sam3Model.from_pretrained("facebook/sam3").to(device)
model.eval()
print("LOADED SAM3")


@app.get("/")
def home():
    return {"message": "SAM 3 server running"}


from fastapi import Response, HTTPException

@app.post("/segment")
async def segment(
    image: UploadFile = File(...),
    prompt: str = Form(...)
    ):
    image_bytes = await image.read()

    image_array = np.frombuffer(image_bytes, np.uint8)
    bgr_image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if bgr_image is None:
        raise HTTPException(400, "Invalid image")

    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    # SAM 3 processing function returns binary masks
    segments = _process_input(rgb_image, prompt)[0]

    buffer = io.BytesIO()

    np.savez_compressed(
        buffer,
        masks=segments["masks"].cpu().numpy().tolist(),
        boxes=segments["boxes"].cpu().numpy().tolist(),
        scores=segments["scores"].cpu().numpy().tolist()
        )

    return Response(
        content=buffer.getvalue(),
        media_type="application/octet-stream"
        )  


def _process_input(frame, prompt):
    """
    Process an RGB image with SAM 3 and generate instance masks.
    """

    image = Image.fromarray(frame)

    inputs = processor(
        images=image,
        text=prompt,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = model(**inputs)

    target_sizes = inputs["original_sizes"].cpu().tolist()

    segments = processor.post_process_instance_segmentation(
        outputs=outputs,
        threshold=0.5,
        mask_threshold=0.3,
        target_sizes=target_sizes
    )

    return segments

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)