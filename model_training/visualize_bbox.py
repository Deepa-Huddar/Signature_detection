import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def draw_bboxes_cv2(images, targets, label_map_reverse=None, output_dir=None):
    """
    Draw bounding boxes on images using OpenCV.
    
    Args:
        images: List of image tensors (C, H, W) or single image tensor
        targets: List of target dicts with 'boxes' and 'labels' keys
        label_map_reverse: Dict mapping label indices to class names
        output_dir: Optional directory to save visualized images
    """
    if label_map_reverse is None:
        label_map_reverse = {0: 'background', 1: 'Signature'}
    
    # Handle single image or batch
    if isinstance(images, torch.Tensor) and images.dim() == 3:
        images = [images]
    
    results = []
    
    for img_idx, (image, target) in enumerate(zip(images, targets)):
        # Convert tensor to numpy array
        if isinstance(image, torch.Tensor):
            image_np = image.permute(1, 2, 0).cpu().numpy()  # C, H, W -> H, W, C
            image_np = (image_np * 255).astype(np.uint8)  # Denormalize if needed
        else:
            image_np = image
        
        # Convert RGB to BGR for OpenCV
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        # Get boxes and labels
        boxes = target['boxes']
        labels = target['labels']
        
        if isinstance(boxes, torch.Tensor):
            boxes = boxes.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        
        # Draw each bounding box
        for box, label in zip(boxes, labels):
            x_min, y_min, x_max, y_max = box
            
            # Convert to integers
            x_min, y_min, x_max, y_max = int(x_min), int(y_min), int(x_max), int(y_max)
            
            # Draw rectangle
            cv2.rectangle(image_bgr, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            
            # Put label text
            label_text = label_map_reverse.get(int(label), f'Class {label}')
            cv2.putText(image_bgr, label_text, (x_min, y_min - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        results.append(image_bgr)
        
        # Save if output directory is provided
        if output_dir:
            output_path = f"{output_dir}/image_{img_idx}.jpg"
            cv2.imwrite(output_path, image_bgr)
            print(f"Saved: {output_path}")
    
    return results


def draw_bboxes_matplotlib(images, targets, label_map_reverse=None, cols=2):
    """
    Draw bounding boxes on images using Matplotlib.
    
    Args:
        images: List of image tensors (C, H, W) or single image tensor
        targets: List of target dicts with 'boxes' and 'labels' keys
        label_map_reverse: Dict mapping label indices to class names
        cols: Number of columns in subplot grid
    """
    if label_map_reverse is None:
        label_map_reverse = {0: 'background', 1: 'Signature'}
    
    # Handle single image or batch
    if isinstance(images, torch.Tensor) and images.dim() == 3:
        images = [images]
    
    num_images = len(images)
    rows = (num_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    if num_images == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for img_idx, (image, target) in enumerate(zip(images, targets)):
        ax = axes[img_idx]
        
        # Convert tensor to numpy array
        if isinstance(image, torch.Tensor):
            image_np = image.permute(1, 2, 0).cpu().numpy()  # C, H, W -> H, W, C
            image_np = (image_np * 255).astype(np.uint8)
        else:
            image_np = image
        
        # Display image
        ax.imshow(image_np)
        ax.set_title(f'Image {img_idx}')
        ax.axis('off')
        
        # Get boxes and labels
        boxes = target['boxes']
        labels = target['labels']
        
        if isinstance(boxes, torch.Tensor):
            boxes = boxes.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        
        # Draw each bounding box
        for box, label in zip(boxes, labels):
            x_min, y_min, x_max, y_max = box
            width = x_max - x_min
            height = y_max - y_min
            
            # Create rectangle patch
            rect = Rectangle((x_min, y_min), width, height, 
                            linewidth=2, edgecolor='lime', facecolor='none')
            ax.add_patch(rect)
            
            # Add label text
            label_text = label_map_reverse.get(int(label), f'Class {label}')
            ax.text(x_min, y_min - 5, label_text, color='lime', 
                   fontsize=10, bbox=dict(facecolor='black', alpha=0.5))
    
    # Remove extra subplots
    for idx in range(num_images, len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    return fig


# Example usage with your dataloader
if __name__ == "__main__":
    from training import data_loader, device, LABEL_MAP
    
    # Reverse the label map for display
    label_map_reverse = {v: k for k, v in LABEL_MAP.items()}
    
    # Get a batch from dataloader
    for images, targets in data_loader:
        print(f"Batch size: {len(images)}")
        print(f"Image shapes: {[img.shape for img in images]}")
        print(f"Targets: {targets}")
        
        # Method 1: Using OpenCV
        print("\n--- Drawing with OpenCV ---")
        result_images = draw_bboxes_cv2(images, targets, label_map_reverse)
        
        # Display first image
        cv2.imshow('Image with Bounding Boxes', result_images[0])
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # Method 2: Using Matplotlib
        print("\n--- Drawing with Matplotlib ---")
        fig = draw_bboxes_matplotlib(images, targets, label_map_reverse)
        plt.show()
        
        break  # Only show first batch
