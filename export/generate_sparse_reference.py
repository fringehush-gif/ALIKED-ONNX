#!/usr/bin/env python3
"""
Generate sparse reference data for C++ validation.

This script runs the sparse ONNX model on test images and saves the outputs
(keypoints, descriptors, scores) as .npz files for C++ validation.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import onnxruntime as ort
from PIL import Image


def load_image(image_path: str, device: str = 'cpu'):
    """Load and preprocess image for ALIKED."""
    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img)

    # Get original size
    orig_h, orig_w = img_np.shape[:2]

    # Pad to be divisible by 32
    pad_h = (32 - orig_h % 32) % 32
    pad_w = (32 - orig_w % 32) % 32

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    img_padded = np.pad(img_np, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode='edge')

    # Normalize to [0, 1] and convert to tensor
    img_tensor = torch.from_numpy(img_padded.astype(np.float32) / 255.0)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]

    return img_tensor.to(device), (orig_h, orig_w), (pad_top, pad_left)


def run_sparse_onnx(onnx_path: str, image_tensor: torch.Tensor, max_keypoints: int = 1000):
    """Run sparse ONNX model."""
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    # Get input names
    input_names = [inp.name for inp in session.get_inputs()]
    print(f"  ONNX inputs: {input_names}")

    # Prepare inputs
    inputs = {'image': image_tensor.cpu().numpy()}

    # Add max_keypoints if model requires it
    if 'max_keypoints' in input_names:
        inputs['max_keypoints'] = np.array(max_keypoints, dtype=np.int64)

    # Run inference
    outputs = session.run(None, inputs)

    keypoints = outputs[0]  # [1, K, 2] normalized [-1, 1]
    descriptors = outputs[1]  # [1, K, C]
    scores = outputs[2]  # [1, K]

    return keypoints[0], descriptors[0], scores[0]


def generate_reference(
    onnx_path: str,
    image_path: str,
    output_dir: str,
    device: str = 'cpu'
):
    """Generate reference data for a single image."""
    print(f"Processing: {image_path}")

    # Load image
    image_tensor, (orig_h, orig_w), (pad_top, pad_left) = load_image(image_path, device)
    print(f"  Original size: {orig_w}x{orig_h}")
    print(f"  Padded size: {image_tensor.shape[3]}x{image_tensor.shape[2]}")

    # Run ONNX
    keypoints_norm, descriptors, scores = run_sparse_onnx(onnx_path, image_tensor)

    print(f"  Keypoints: {keypoints_norm.shape}")
    print(f"  Descriptors: {descriptors.shape}")
    print(f"  Scores: {scores.shape}")

    # Convert keypoints to pixel coordinates (for reference)
    padded_h, padded_w = image_tensor.shape[2], image_tensor.shape[3]
    keypoints_pixel = np.zeros_like(keypoints_norm)
    keypoints_pixel[:, 0] = (keypoints_norm[:, 0] + 1) * 0.5 * (padded_w - 1) - pad_left
    keypoints_pixel[:, 1] = (keypoints_norm[:, 1] + 1) * 0.5 * (padded_h - 1) - pad_top

    # Filter keypoints outside original image bounds (matching C++ behavior)
    valid_mask = (
        (keypoints_pixel[:, 0] >= 0) &
        (keypoints_pixel[:, 0] < orig_w) &
        (keypoints_pixel[:, 1] >= 0) &
        (keypoints_pixel[:, 1] < orig_h)
    )

    keypoints_norm = keypoints_norm[valid_mask]
    keypoints_pixel = keypoints_pixel[valid_mask]
    descriptors = descriptors[valid_mask]
    scores = scores[valid_mask]

    print(f"  Valid keypoints (in original image): {valid_mask.sum()}/{len(valid_mask)}")

    # Save reference
    os.makedirs(output_dir, exist_ok=True)
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(output_dir, f"sparse_reference_{image_name}.npz")

    np.savez(
        output_path,
        keypoints_norm=keypoints_norm.astype(np.float32),
        keypoints_pixel=keypoints_pixel.astype(np.float32),
        descriptors=descriptors.astype(np.float32),
        scores=scores.astype(np.float32),
        image_size=np.array([orig_h, orig_w], dtype=np.int32),
        padded_size=np.array([padded_h, padded_w], dtype=np.int32),
    )

    print(f"  Saved: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description='Generate sparse reference data')
    parser.add_argument('--onnx', type=str, required=True,
                        help='Path to sparse ONNX model')
    parser.add_argument('--image', type=str, default=None,
                        help='Single image to process')
    parser.add_argument('--image-dir', type=str, default=None,
                        help='Directory of images to process')
    parser.add_argument('--output', type=str, default='cpp_test/data/references',
                        help='Output directory for reference data')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use')

    args = parser.parse_args()

    if args.image:
        generate_reference(args.onnx, args.image, args.output, args.device)
    elif args.image_dir:
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            import glob
            for image_path in glob.glob(os.path.join(args.image_dir, ext)):
                generate_reference(args.onnx, image_path, args.output, args.device)
    else:
        print("Error: Specify --image or --image-dir")
        return 1

    print("\nDone!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
