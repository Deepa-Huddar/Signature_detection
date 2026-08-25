# import argparse
# from html import parser
import os

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as F
from torchvision.models.detection import ssd300_vgg16
import torchvision
# from training import Config, create_model


LABEL_NAMES = {0: "background", 1: "Signature"}


def load_model(device):
    model = ssd300_vgg16(weights=None)
    weight_path = "weights_ssd_vgg16_model.pth"

    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Model checkpoint not found: {weight_path}")

    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def infer_single_image(model, image_path, device, threshold=0.5):
    image = Image.open(image_path).convert("RGB")
    original = np.array(image)
    original_width, original_height = image.size  # Get original dimensions
    
    image_resized = torchvision.transforms.functional.resize(image, (300, 300))
    # image_tensor = torchvision.transforms.functional.to_tensor(image_resized)
    input_tensor = F.to_tensor(image_resized).unsqueeze(0).to(device)

    with torch.no_grad():
        predictions = model(input_tensor)[0]

    output_image = original.copy()
    detections = []
    
    # Calculate scale factors to denormalize from 300x300 back to original size
    scale_x = original_width / 300.0
    scale_y = original_height / 300.0

    for box, score, label in zip(predictions["boxes"], predictions["scores"], predictions["labels"]):
        score_value = float(score.item())
        if score_value < threshold:
            continue

        label_id = int(label.item())
        if label_id not in LABEL_NAMES:
            continue

        # Denormalize bounding box coordinates
        x1, y1, x2, y2 = box.tolist()
        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)
        
        print(f"Detected {LABEL_NAMES[label_id]} with score {score_value:.2f} at box ({x1}, {y1}, {x2}, {y2})")
        cv2.rectangle(output_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            output_image,
            f"{LABEL_NAMES[label_id]}: {score_value:.2f}",
            (x1, max(0, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        detections.append({
            "label": label_id,
            "score": score_value,
            "box": (x1, y1, x2, y2),
        })

    return output_image, detections


def main():
    # parser = argparse.ArgumentParser(description="Run SSD inference for signature detection.")
    # parser.add_argument("--image", type=str, required=True, help="Path to the input image")
    # parser.add_argument("--threshold", type=float, default=0.5, help="Minimum confidence to draw a box")
    # parser.add_argument("--output", type=str, default=None, help="Output image path (optional)")
    # args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    image_folder = r"C:\Users\mkman\OneDrive\Documents\Deepa_tech\Signatrure_images\image_signatures"
    threshold = 0.5
    import os
    for file in os.listdir(image_folder):
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(image_folder, file)
            print(f"Processing image: {image_path}")
            result_image, detections = infer_single_image(model, image_path, device, threshold=threshold)
            output_path = os.path.join(r"C:\Users\mkman\OneDrive\Documents\Deepa_tech\Signatrure_images\testing_signatures", f"{os.path.splitext(file)[0]}_detected.png")
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            cv2.imwrite(output_path, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
            print(f"Detections found: {len(detections)}")
            for det in detections:
                print(f"  {LABEL_NAMES[det['label']]} score={det['score']:.3f} box={det['box']}")
            print(f"Saved output to: {output_path}")
    # result_image, detections = infer_single_image(model, image_path, device, threshold=threshold)
    # output_path = r"C:\Users\mkman\OneDrive\Documents\Deepa_tech\Signatrure_images\testing_signatures\53_page_1_detected.png"
    # if args.output is None:
    #     base, ext = os.path.splitext(args.image)
    #     output_path = f"{base}_detected{ext or '.jpg'}"
    # else:
    #     output_path = args.output

    # os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    # cv2.imwrite(output_path, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))

    # print(f"Detections found: {len(detections)}")
    # for det in detections:
    #     print(f"  {LABEL_NAMES[det['label']]} score={det['score']:.3f} box={det['box']}")
    # print(f"Saved output to: {output_path}")


if __name__ == "__main__":
    main()
