import cv2
import torch
from torchvision.transforms import functional as F

import torch
from torchvision.models.detection import ssd300_vgg16

print("Loading the model")
# 1. Re-create the model architecture (match num_classes to your training setup)
model = ssd300_vgg16(num_classes=3)
print("1)` Model architecture created.")
# 2. Load the saved weights
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
path = "weights/custom_ssd_model.pth"  # Update with your actual path
print(f"Loading weights from {path}")
model.load_state_dict(torch.load(path, map_location=device), strict=False)
print("Model loaded successfully.")
# 3. Move to device and set to evaluation mode
model.to(device)
model.eval()
# 2. Read and preprocess image
image_path = 'C:\\Users\\mkman\\OneDrive\\Documents\\Deepa_tech\\Signatrure_images\\image_signatures\\1_page_1.png'
original_image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
input_tensor = F.to_tensor(image_rgb).unsqueeze(0)

# 3. Run inference
with torch.no_grad():
  predictions = model(input_tensor)[0]

# 4. Filter and draw high-confidence boxes (> 0.7 score)
score_threshold = 0.9
for box, score, label in zip(
    predictions['boxes'], predictions['scores'], predictions['labels']
):
  if score > score_threshold:
    x1, y1, x2, y2 = map(int, box.tolist())
    cv2.rectangle(original_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        original_image,
        f'ID: {label.item()} ({score:.2f})',
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2,
    )

# 5. Save or display result
cv2.imwrite('C:\\Users\\mkman\\OneDrive\\Documents\\Deepa_tech\\Signatrure_images\\output_detected.jpg', original_image)
