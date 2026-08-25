from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI, File, HTTPException, Query, RedirectResponse, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision.models.detection import ssd300_vgg16
from torchvision.transforms import functional as F


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "weights_ssd_vgg16_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_INPUT_SIZE = (300, 300)
LABEL_NAMES = {1: "Signature"}

model = None


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")
    print("MODEL_PATH:", MODEL_PATH)
    detector = ssd300_vgg16(weights=None)#, num_classes=2)
    detector.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE), strict=False)
    detector.to(DEVICE)
    detector.eval()
    return detector


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model
    model = load_model()
    yield
    model = None


app = FastAPI(title="Signature Detection API", lifespan=lifespan)


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


def detect_signatures(image: Image.Image, threshold: float):
    original_width, original_height = image.size
    resized_image = image.resize(MODEL_INPUT_SIZE)
    input_tensor = F.to_tensor(resized_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prediction = model(input_tensor)[0]

    scale_x = original_width / MODEL_INPUT_SIZE[0]
    scale_y = original_height / MODEL_INPUT_SIZE[1]
    detections = []

    for box, score, label in zip(
        prediction["boxes"], prediction["scores"], prediction["labels"]
    ):
        score_value = float(score)
        label_id = int(label)
        if score_value < threshold or label_id not in LABEL_NAMES:
            continue

        x1, y1, x2, y2 = box.tolist()
        detections.append(
            {
                "label": LABEL_NAMES[label_id],
                "score": score_value,
                "box": {
                    "x1": max(0, min(original_width, round(x1 * scale_x))),
                    "y1": max(0, min(original_height, round(y1 * scale_y))),
                    "x2": max(0, min(original_width, round(x2 * scale_x))),
                    "y2": max(0, min(original_height, round(y2 * scale_y))),
                },
            }
        )

    return detections


@app.post("/detect-signature")
async def detect_signature(
    image: Annotated[UploadFile, File(...)],
    threshold: Annotated[float, Query(ge=0.0, le=1.0)] = 0.5,
):
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="The uploaded file must be an image")

    try:
        image_data = await image.read()
        uploaded_image = Image.open(BytesIO(image_data)).convert("RGB")
    except (UnidentifiedImageError, ValueError):
        raise HTTPException(status_code=400, detail="Unable to decode the uploaded image")

    return {
        "width": uploaded_image.width,
        "height": uploaded_image.height,
        "detections": detect_signatures(uploaded_image, threshold),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9100, log_level="info")