"""
Quick visualization snippet for dataloader debugging
Add this to your training.py for quick testing
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def quick_visualize(images, targets, label_map={0: 'background', 1: 'Signature'}):
    """
    Simple function to visualize bounding boxes from a single batch
    
    Usage:
        for images, targets in data_loader:
            quick_visualize(images, targets)
            break
    """
    
    fig, axes = plt.subplots(1, len(images), figsize=(5*len(images), 5))
    if len(images) == 1:
        axes = [axes]
    
    for idx, (image, target) in enumerate(zip(images, targets)):
        ax = axes[idx]
        
        # Convert tensor to numpy
        img_np = image.permute(1, 2, 0).cpu().numpy()
        # Denormalize if values are between 0-1
        if img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)
        else:
            img_np = img_np.astype(np.uint8)
        
        ax.imshow(img_np)
        ax.set_title(f'Image {idx}')
        
        # Draw bounding boxes
        boxes = target['boxes'].cpu().numpy()
        labels = target['labels'].cpu().numpy()
        
        for box, label in zip(boxes, labels):
            x1, y1, x2, y2 = box
            width, height = x2 - x1, y2 - y1
            
            # Draw rectangle
            rect = Rectangle((x1, y1), width, height, 
                            linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
            
            # Add label
            class_name = label_map.get(int(label), f'Class {label}')
            print(f"Label: {class_name}, Box: {box}")
            ax.text(x1, y1-3, class_name, color='red', fontsize=9,
                   bbox=dict(facecolor='yellow', alpha=0.7))
        
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()


# Add this to your training.py after the dataloader loop to test:
if __name__ == "__main__":
    from training import data_loader, LABEL_MAP
    
    for images, targets in data_loader:
        quick_visualize(images, targets, LABEL_MAP)
        break
