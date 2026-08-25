import os
import cv2
from quick_viz import quick_visualize
import torch
import xml.etree.ElementTree as ET
from torch.utils.data import Dataset, DataLoader
import os
import torch
import xml.etree.ElementTree as ET
from PIL import Image
import torchvision
from torchvision.models.detection import ssd300_vgg16
import torchvision.models.detection as models

LABEL_MAP={'background': 0, 'Signature': 1}
class XMLDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, anno_dir, class_map, transforms=None):
        self.image_dir = image_dir
        self.anno_dir = anno_dir
        self.class_map = class_map
        self.transforms = transforms
        self.imgs = sorted(os.listdir(image_dir))

    def __getitem__(self, idx):
        img_name = self.imgs[idx]
        img_path = os.path.join(self.image_dir, img_name)
        xml_path = os.path.join(self.anno_dir, img_name.rsplit('.', 1)[0] + '.xml')
        
        image = Image.open(img_path).convert("RGB")
        w, h = image.size    
        # Resize image to SSD300 required input size
        image_resized = torchvision.transforms.functional.resize(image, (300, 300))
        image_tensor = torchvision.transforms.functional.to_tensor(image_resized)
        
        # Parse XML file
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        boxes = []
        labels = []
        for obj in root.findall('object'):
            label = obj.find('name').text
            labels.append(self.class_map[label])
            
            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)

            # Scale coordinates to fit the 300x300 image size
            xmin_scaled = (xmin / w) * 300.0
            ymin_scaled = (ymin / h) * 300.0
            xmax_scaled = (xmax / w) * 300.0
            ymax_scaled = (ymax / h) * 300.0


            boxes.append([xmin_scaled, ymin_scaled, xmax_scaled, ymax_scaled])
            
        # boxes = torch.as_tensor(boxes, dtype=torch.float32)
        # target_tensor = torch.as_tensor(labels, dtype=torch.int64)
        print("labels: ", labels)
        target_tensor = {
        "boxes": torch.as_tensor(boxes, dtype=torch.float32),
        "labels": torch.as_tensor(labels, dtype=torch.int64)
    }
        
        if self.transforms:
            image, target = self.transforms(image, target)
            
        return image_tensor, target_tensor

    def __len__(self):
        return len(self.imgs)

def collate_fn(batch):
    return tuple(zip(*batch))


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
images_dir = r"C:\Users\mkman\OneDrive\Documents\Deepa_tech\Signatrure_images\image_signatures"
annot_dir = r"C:\Users\mkman\OneDrive\Documents\Deepa_tech\Signatrure_images\annotated_data"
dataset = XMLDataset(images_dir, annot_dir, LABEL_MAP)
data_loader = torch.utils.data.DataLoader(
    dataset, batch_size=2, shuffle=True, collate_fn=collate_fn
)

for images, targets in data_loader:
        images = list(image for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        print(f"Images batch shape: {[img.size for img in images]}")
        print(f"Targets: {targets}")
        # break

def load_ssd_model(num_classes):
    model = ssd300_vgg16(weights=models.SSD300_VGG16_Weights.DEFAULT)
    model.to(device)
    import torch
    # model.load_state_dict(torch.load(r"C:\Users\mkman\OneDrive\Documents\Deepa_tech\ssd300_mAP_77.43_v2.pth", map_location=device), strict=False)
    return model
    
    # Modify
# model = load_ssd_model(len(LABEL_MAP))


data_loader = torch.utils.data.DataLoader(
    dataset, batch_size=2, shuffle=True, collate_fn=collate_fn
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = load_ssd_model(num_classes=len(LABEL_MAP))
# print("Model : ", model)
model.to(device)

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=1e-4, momentum=0.9, weight_decay=0.0005)

model.train()
prev_loss=10000 
def train_save_model(epochs, data_loader, model, optimizer, device):
    model.train()
    for epoch in range(50):
        for images, targets in data_loader:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
        print(f"Epoch {epoch} Loss: {losses.item():.4f}")
        if losses.item() < prev_loss:
            prev_loss = losses.item()
            print(f"Saving model checkpoint at epoch {epoch} with loss {losses.item():.4f}")
            torch.save(model.state_dict(), 'weights_ssd_vgg16_model.pth')


# for images, targets in data_loader:
#         quick_visualize(images, targets, LABEL_MAP)
#         break