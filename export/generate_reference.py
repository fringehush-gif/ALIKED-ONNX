#!/usr/bin/env python3
"""
ALIKED Reference Output Generator

Generates reference outputs for C++ validation by running the full ALIKED pipeline
on test images and saving keypoints, descriptors, and scores.

Usage:
    python export/generate_reference.py --model aliked-n32 --images path/to/images --output cpp_test/data/references
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # Add export folder

import numpy as np
import torch

# Register DCN ONNX symbolic (in case we need to compare with ONNX)
from deform_conv2 import register_deform_conv2d_onnx_op
register_deform_conv2d_onnx_op(use_gathernd=True)

from nets.aliked import ALIKED, ALIKED_CFGS


def generate_synthetic_images(output_dir: str, sizes: list = None):
    """
    Generate synthetic test images of various sizes.

    Args:
        output_dir: Directory to save images
        sizes: List of (H, W) tuples

    Returns:
        List of image paths
    """
    try:
        from PIL import Image
    except ImportError:
        print("PIL not installed, generating raw numpy arrays instead")
        Image = None

    if sizes is None:
        sizes = [
            (480, 640),    # VGA
            (720, 1280),   # HD
            (1080, 1920),  # Full HD
            (500, 700),    # Arbitrary
            (333, 555),    # Arbitrary odd
        ]

    os.makedirs(output_dir, exist_ok=True)
    image_paths = []

    for h, w in sizes:
        # Generate a synthetic image with some patterns for feature detection
        np.random.seed(42)  # Reproducible

        # Create base with noise
        img = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)

        # Add some corners/edges for keypoint detection
        n_shapes = 20
        for _ in range(n_shapes):
            cx, cy = np.random.randint(20, w-20), np.random.randint(20, h-20)
            size = np.random.randint(10, 50)
            color = np.random.randint(0, 255, 3)

            # Draw filled rectangle
            x1, y1 = max(0, cx-size//2), max(0, cy-size//2)
            x2, y2 = min(w, cx+size//2), min(h, cy+size//2)
            img[y1:y2, x1:x2] = color

        name = f"synthetic_{h}x{w}"
        if Image:
            path = os.path.join(output_dir, f"{name}.png")
            Image.fromarray(img).save(path)
        else:
            path = os.path.join(output_dir, f"{name}.npy")
            np.save(path, img)

        image_paths.append(path)
        print(f"  Generated: {path}")

    return image_paths


def generate_reference_data(
    model_name: str = 'aliked-n32',
    image_paths: list = None,
    output_dir: str = 'cpp_test/data/references',
    device: str = 'cpu',
    top_k: int = -1,
    scores_th: float = 0.2,
    n_limit: int = 5000,
):
    """
    Generate reference data for each input image.

    Args:
        model_name: ALIKED model variant
        image_paths: List of image paths
        output_dir: Directory to save reference data
        device: Device to run inference on
        top_k: Top-K mode (-1 for threshold mode)
        scores_th: Score threshold
        n_limit: Maximum number of keypoints

    Returns:
        List of reference data file paths
    """
    try:
        from PIL import Image
        from torchvision.transforms import ToTensor
    except ImportError:
        print("Error: PIL and torchvision required")
        return []

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading model: {model_name}")
    model = ALIKED(
        model_name=model_name,
        device=device,
        top_k=top_k,
        scores_th=scores_th,
        n_limit=n_limit,
        load_pretrained=True,
    )
    model.eval()

    reference_paths = []

    for img_path in image_paths:
        print(f"\nProcessing: {img_path}")

        # Load image
        if img_path.endswith('.npy'):
            img_array = np.load(img_path)
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float() / 255.0
        else:
            img = Image.open(img_path).convert('RGB')
            img_tensor = ToTensor()(img)

        img_tensor = img_tensor.to(device).unsqueeze(0)
        h, w = img_tensor.shape[-2:]
        print(f"  Image size: {h}x{w}")

        # Run model components separately to avoid cuda.synchronize() in forward()
        with torch.no_grad():
            # Extract dense features
            feature_map, score_map = model.extract_dense_map(img_tensor)
            # Detect keypoints
            keypoints, kptscores, scoredispersitys = model.dkd(score_map)
            # Extract descriptors
            descriptors, offsets = model.desc_head(feature_map, keypoints)

        # Extract outputs (convert from normalized coords to pixel coords)
        keypoints = keypoints[0].cpu().numpy()  # (N, 2) in [-1, 1]
        descriptors = descriptors[0].cpu().numpy()  # (N, D)
        scores = kptscores[0].cpu().numpy()  # (N,)
        score_map_np = score_map[0, 0].cpu().numpy()  # (H, W)

        # Convert keypoints from normalized to pixel coordinates
        # In ALIKED: kpts_pixel = wh * (kpts + 1) / 2
        wh = np.array([w - 1, h - 1])
        keypoints_pixel = wh * (keypoints + 1) / 2

        print(f"  Detected {len(keypoints)} keypoints")
        print(f"  Descriptor dim: {descriptors.shape[1] if len(descriptors) > 0 else 'N/A'}")
        print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]" if len(scores) > 0 else "  No keypoints")

        # Save reference data
        name = Path(img_path).stem
        ref_path = os.path.join(output_dir, f"reference_{name}.npz")

        np.savez(
            ref_path,
            # Keypoints in pixel coordinates (x, y)
            keypoints_pixel=keypoints_pixel.astype(np.float32),
            # Keypoints in normalized coordinates [-1, 1]
            keypoints_norm=keypoints.astype(np.float32),
            # Descriptors (N, D)
            descriptors=descriptors.astype(np.float32),
            # Keypoint scores
            scores=scores.astype(np.float32),
            # Full score map (H, W)
            score_map=score_map_np.astype(np.float32),
            # Image dimensions
            image_height=h,
            image_width=w,
            # Model config
            model_name=model_name,
            top_k=top_k,
            scores_th=scores_th,
            n_limit=n_limit,
        )

        reference_paths.append(ref_path)
        print(f"  Saved: {ref_path}")

    return reference_paths


def generate_dense_reference(
    model_name: str = 'aliked-n32',
    image_paths: list = None,
    output_dir: str = 'cpp_test/data/references',
    device: str = 'cpu',
):
    """
    Generate dense feature map references (for validating ONNX inference in C++).

    Args:
        model_name: ALIKED model variant
        image_paths: List of image paths
        output_dir: Directory to save reference data
        device: Device to run inference on
    """
    try:
        from PIL import Image
        from torchvision.transforms import ToTensor
    except ImportError:
        print("Error: PIL and torchvision required")
        return

    from export.export_onnx import ALIKEDDenseONNX

    os.makedirs(output_dir, exist_ok=True)

    print(f"\nGenerating dense feature references...")
    base_model = ALIKED(model_name=model_name, device=device, load_pretrained=True)
    base_model.eval()

    dense_model = ALIKEDDenseONNX(base_model)
    dense_model.to(device)
    dense_model.eval()

    for img_path in image_paths:
        print(f"Processing (dense): {img_path}")

        if img_path.endswith('.npy'):
            img_array = np.load(img_path)
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float() / 255.0
        else:
            img = Image.open(img_path).convert('RGB')
            img_tensor = ToTensor()(img)

        img_tensor = img_tensor.to(device).unsqueeze(0)
        h, w = img_tensor.shape[-2:]

        # Pad to 32
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        pad_top, pad_bottom = pad_h // 2, pad_h - pad_h // 2
        pad_left, pad_right = pad_w // 2, pad_w - pad_w // 2

        padded = torch.nn.functional.pad(img_tensor, [pad_left, pad_right, pad_top, pad_bottom], mode='replicate')

        # Run dense model
        with torch.no_grad():
            feature_map, score_map = dense_model(padded)

        # Save (keep padded versions for easier C++ comparison)
        name = Path(img_path).stem
        dense_path = os.path.join(output_dir, f"dense_{name}.npz")

        np.savez(
            dense_path,
            # Padded input
            padded_image=padded.cpu().numpy().astype(np.float32),
            # Feature map (B, D, H, W)
            feature_map=feature_map.cpu().numpy().astype(np.float32),
            # Score map (B, 1, H, W)
            score_map=score_map.cpu().numpy().astype(np.float32),
            # Padding info
            padding=(pad_top, pad_bottom, pad_left, pad_right),
            original_height=h,
            original_width=w,
        )

        print(f"  Saved dense: {dense_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate ALIKED reference outputs')
    parser.add_argument('--model', type=str, default='aliked-n32',
                        choices=list(ALIKED_CFGS.keys()),
                        help='Model variant')
    parser.add_argument('--images', type=str, default=None,
                        help='Directory containing test images')
    parser.add_argument('--output', type=str, default='cpp_test/data/references',
                        help='Output directory for references')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device for inference')
    parser.add_argument('--generate-synthetic', action='store_true',
                        help='Generate synthetic test images')
    parser.add_argument('--top-k', type=int, default=-1,
                        help='Top-K keypoints (-1 for threshold mode)')
    parser.add_argument('--scores-th', type=float, default=0.2,
                        help='Score threshold')
    parser.add_argument('--n-limit', type=int, default=5000,
                        help='Maximum number of keypoints')
    parser.add_argument('--dense', action='store_true',
                        help='Also generate dense feature map references')

    args = parser.parse_args()

    image_paths = []

    # Generate synthetic images if requested
    if args.generate_synthetic:
        print("Generating synthetic test images...")
        synth_dir = os.path.join(os.path.dirname(args.output), 'test_images')
        image_paths = generate_synthetic_images(synth_dir)

    # Add images from directory
    if args.images:
        import glob
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            image_paths.extend(glob.glob(os.path.join(args.images, ext)))

    if not image_paths:
        print("No images found. Use --generate-synthetic or --images to specify images.")
        sys.exit(1)

    print(f"\nProcessing {len(image_paths)} images...")

    # Generate keypoint references
    ref_paths = generate_reference_data(
        model_name=args.model,
        image_paths=image_paths,
        output_dir=args.output,
        device=args.device,
        top_k=args.top_k,
        scores_th=args.scores_th,
        n_limit=args.n_limit,
    )

    # Generate dense feature references if requested
    if args.dense:
        generate_dense_reference(
            model_name=args.model,
            image_paths=image_paths,
            output_dir=args.output,
            device=args.device,
        )

    print(f"\nGenerated {len(ref_paths)} reference files")
    print(f"Output directory: {args.output}")


if __name__ == '__main__':
    main()
