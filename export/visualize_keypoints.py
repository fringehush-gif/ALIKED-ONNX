#!/usr/bin/env python3
"""
Visualize keypoints detected by original ALIKED, ONNX, and C++ implementations.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # Add export folder

# Project root directory
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import cv2
from PIL import Image
import onnxruntime as ort

# Patch cuda.synchronize for CPU-only PyTorch
if not torch.cuda.is_available():
    torch.cuda.synchronize = lambda *args, **kwargs: None

from nets.aliked import ALIKED


def load_and_pad_image(image_path: str):
    """Load image and pad to be divisible by 32."""
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = img.shape[:2]

    # Pad to be divisible by 32
    pad_h = (32 - orig_h % 32) % 32
    pad_w = (32 - orig_w % 32) % 32

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    img_padded = np.pad(img_rgb, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode='edge')

    # Normalize to [0, 1] and convert to tensor
    img_tensor = torch.from_numpy(img_padded.astype(np.float32) / 255.0)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]

    return img, img_tensor, (orig_h, orig_w), (pad_top, pad_left)


def run_original(model, image_path: str):
    """Run original ALIKED model."""
    img_pil = Image.open(image_path).convert('RGB')
    result = model.run(img_pil)

    keypoints = result['keypoints']
    scores = result['scores']

    # Handle both numpy and torch outputs
    if hasattr(keypoints, 'cpu'):
        keypoints_np = keypoints.cpu().numpy()
    else:
        keypoints_np = np.asarray(keypoints)

    if hasattr(scores, 'cpu'):
        scores_np = scores.cpu().numpy()
    else:
        scores_np = np.asarray(scores)

    return keypoints_np, scores_np


def run_onnx(session, image_tensor: torch.Tensor, orig_size, pad_offset, max_keypoints=1000, min_score=0.2):
    """Run sparse ONNX model."""
    inputs = {'image': image_tensor.cpu().numpy()}

    input_names = [inp.name for inp in session.get_inputs()]
    if 'max_keypoints' in input_names:
        inputs['max_keypoints'] = np.array(max_keypoints, dtype=np.int64)
    if 'min_score' in input_names:
        inputs['min_score'] = np.array(min_score, dtype=np.float32)

    outputs = session.run(None, inputs)

    keypoints_norm = outputs[0][0]  # [K, 2] in [-1, 1]
    scores = outputs[2][0]  # [K]

    # Convert normalized coords to pixel coords in original image
    orig_h, orig_w = orig_size
    pad_top, pad_left = pad_offset
    padded_h, padded_w = image_tensor.shape[2], image_tensor.shape[3]

    keypoints_pixel = np.zeros_like(keypoints_norm)
    keypoints_pixel[:, 0] = (keypoints_norm[:, 0] + 1) * 0.5 * (padded_w - 1) - pad_left
    keypoints_pixel[:, 1] = (keypoints_norm[:, 1] + 1) * 0.5 * (padded_h - 1) - pad_top

    # Filter keypoints outside original image
    valid_mask = (
        (keypoints_pixel[:, 0] >= 0) &
        (keypoints_pixel[:, 0] < orig_w) &
        (keypoints_pixel[:, 1] >= 0) &
        (keypoints_pixel[:, 1] < orig_h) &
        (scores > 0)  # Filter zero-score keypoints
    )

    return keypoints_pixel[valid_mask], scores[valid_mask]


def draw_keypoints(img, keypoints, scores, color=(0, 255, 0)):
    """Draw keypoints on image."""
    vis = img.copy()

    # Sort by score (draw lower scores first so higher scores are on top)
    order = np.argsort(scores)

    for idx in order:
        x, y = keypoints[idx]
        score = scores[idx]

        # Color intensity based on score
        intensity = min(255, int(score * 255 * 2))
        pt_color = (0, intensity, 0)

        # Draw circle
        cv2.circle(vis, (int(x), int(y)), 3, pt_color, -1)
        cv2.circle(vis, (int(x), int(y)), 4, (0, 0, 0), 1)

    return vis


def visualize_all(image_path, original_model, onnx_session, output_dir_orig, output_dir_onnx):
    """Visualize keypoints for original and ONNX models."""
    img, img_tensor, orig_size, pad_offset = load_and_pad_image(image_path)

    # Run original
    kpts_orig, scores_orig = run_original(original_model, image_path)

    # Run ONNX
    kpts_onnx, scores_onnx = run_onnx(onnx_session, img_tensor, orig_size, pad_offset)

    # Draw visualizations
    vis_orig = draw_keypoints(img, kpts_orig, scores_orig)
    vis_onnx = draw_keypoints(img, kpts_onnx, scores_onnx)

    # Save
    os.makedirs(output_dir_orig, exist_ok=True)
    os.makedirs(output_dir_onnx, exist_ok=True)

    base_name = os.path.basename(image_path)

    cv2.imwrite(os.path.join(output_dir_orig, base_name), vis_orig)
    cv2.imwrite(os.path.join(output_dir_onnx, base_name), vis_onnx)

    print(f"{base_name}:")
    print(f"  Original: {len(kpts_orig)} keypoints")
    print(f"  ONNX: {len(kpts_onnx)} keypoints")

    return len(kpts_orig), len(kpts_onnx)


def main():
    # Paths
    test_images_dir = os.path.join(ROOT_DIR, 'cpp_test/data/test_images')
    onnx_path = os.path.join(ROOT_DIR, 'models/aliked-n32_dynamic.onnx')
    output_dir_orig = os.path.join(ROOT_DIR, 'cpp_test/data/vis_original')
    output_dir_onnx = os.path.join(ROOT_DIR, 'cpp_test/data/vis_onnx')

    # Load original model
    print("Loading original ALIKED model...")
    original_model = ALIKED(
        model_name='aliked-n32',
        device='cpu',
        top_k=-1,
        scores_th=0.2,
        n_limit=1000,
        load_pretrained=True
    )
    original_model.eval()

    # Load ONNX model
    print("Loading ONNX model...")
    onnx_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    # Process all test images
    print("\nProcessing images...")
    for filename in sorted(os.listdir(test_images_dir)):
        if filename.endswith('.png') or filename.endswith('.jpg'):
            image_path = os.path.join(test_images_dir, filename)
            visualize_all(image_path, original_model, onnx_session, output_dir_orig, output_dir_onnx)

    print(f"\nResults saved to:")
    print(f"  Original: {output_dir_orig}")
    print(f"  ONNX: {output_dir_onnx}")


if __name__ == '__main__':
    main()
