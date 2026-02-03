#!/usr/bin/env python3
"""
ALIKED ONNX Validation Script

Validates that the exported ONNX model produces the same outputs as the PyTorch model.

Usage:
    python export/validate_export.py --onnx models/aliked-n32.onnx --model aliked-n32
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # Add export folder

import numpy as np
import torch

# Register DCN ONNX symbolic
from deform_conv2 import register_deform_conv2d_onnx_op
register_deform_conv2d_onnx_op(use_gathernd=True)

from nets.aliked import ALIKED, ALIKED_CFGS
from export.export_onnx import ALIKEDDenseONNX


def pad_to_32(image: torch.Tensor) -> tuple:
    """Pad image to be divisible by 32, return padded image and padding info."""
    _, _, h, w = image.shape
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    padded = torch.nn.functional.pad(image, [pad_left, pad_right, pad_top, pad_bottom], mode='replicate')
    return padded, (pad_top, pad_bottom, pad_left, pad_right)


def unpad(tensor: torch.Tensor, padding: tuple) -> torch.Tensor:
    """Remove padding from tensor."""
    pad_top, pad_bottom, pad_left, pad_right = padding
    h, w = tensor.shape[-2:]
    return tensor[..., pad_top:h-pad_bottom if pad_bottom else h, pad_left:w-pad_right if pad_right else w]


def validate_onnx(
    onnx_path: str,
    model_name: str = 'aliked-n32',
    test_sizes: list = None,
    tolerance: float = 1e-4,
    device: str = 'cpu',
):
    """
    Validate ONNX model against PyTorch model.

    Args:
        onnx_path: Path to ONNX model
        model_name: ALIKED model variant name
        test_sizes: List of (H, W) tuples to test
        tolerance: Maximum allowed absolute difference
        device: Device for PyTorch model

    Returns:
        True if validation passes, False otherwise
    """
    if test_sizes is None:
        # Try to detect resolution from filename (e.g., aliked-n32_480x640.onnx)
        import re
        match = re.search(r'_(\d+)x(\d+)\.onnx$', onnx_path)
        if match:
            h, w = int(match.group(1)), int(match.group(2))
            test_sizes = [(h, w)]
            print(f"Detected model resolution from filename: {h}x{w}")
        else:
            # Default - only 480x640 is safe
            # Note: Due to limitations in the DCN ONNX symbolic, only sizes with the
            # same spatial dimensions as the export size work correctly.
            test_sizes = [
                (480, 640),    # Default export size
            ]

    # Load ONNX model
    try:
        import onnxruntime as ort
    except ImportError:
        print("Error: onnxruntime not installed. Run: pip install onnxruntime")
        return False

    print(f"Loading ONNX model: {onnx_path}")
    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    # Load PyTorch model
    print(f"Loading PyTorch model: {model_name}")
    base_model = ALIKED(
        model_name=model_name,
        device=device,
        load_pretrained=True
    )
    base_model.eval()

    pytorch_model = ALIKEDDenseONNX(base_model)
    pytorch_model.to(device)
    pytorch_model.eval()

    all_passed = True

    for h, w in test_sizes:
        print(f"\nTesting size: {h}x{w}")

        # Create random input
        image = torch.rand(1, 3, h, w, device=device)

        # Pad to be divisible by 32
        padded_image, padding = pad_to_32(image)
        print(f"  Padded size: {padded_image.shape[-2]}x{padded_image.shape[-1]}")

        # Run PyTorch model
        with torch.no_grad():
            pt_feature_map, pt_score_map = pytorch_model(padded_image)

        # Run ONNX model
        onnx_inputs = {'image': padded_image.cpu().numpy()}
        onnx_outputs = ort_session.run(None, onnx_inputs)
        onnx_feature_map = torch.from_numpy(onnx_outputs[0])
        onnx_score_map = torch.from_numpy(onnx_outputs[1])

        # Compare outputs
        feature_diff = torch.abs(pt_feature_map.cpu() - onnx_feature_map).max().item()
        score_diff = torch.abs(pt_score_map.cpu() - onnx_score_map).max().item()

        feature_mean_diff = torch.abs(pt_feature_map.cpu() - onnx_feature_map).mean().item()
        score_mean_diff = torch.abs(pt_score_map.cpu() - onnx_score_map).mean().item()

        print(f"  Feature map - max diff: {feature_diff:.6e}, mean diff: {feature_mean_diff:.6e}")
        print(f"  Score map   - max diff: {score_diff:.6e}, mean diff: {score_mean_diff:.6e}")

        passed = feature_diff < tolerance and score_diff < tolerance
        if passed:
            print(f"  PASSED (tolerance: {tolerance})")
        else:
            print(f"  FAILED (tolerance: {tolerance})")
            all_passed = False

    return all_passed


def run_inference_comparison(
    onnx_path: str,
    image_path: str,
    model_name: str = 'aliked-n32',
    device: str = 'cpu',
):
    """
    Run inference on a real image and compare PyTorch vs ONNX.

    Args:
        onnx_path: Path to ONNX model
        image_path: Path to test image
        model_name: ALIKED model variant name
        device: Device for PyTorch model
    """
    try:
        from PIL import Image
        from torchvision.transforms import ToTensor
        import onnxruntime as ort
    except ImportError as e:
        print(f"Missing dependency: {e}")
        return

    print(f"\nRunning inference comparison on: {image_path}")

    # Load image
    img = Image.open(image_path).convert('RGB')
    img_tensor = ToTensor()(img).unsqueeze(0).to(device)
    print(f"  Image size: {img_tensor.shape[-2]}x{img_tensor.shape[-1]}")

    # Pad to be divisible by 32
    padded_image, padding = pad_to_32(img_tensor)
    print(f"  Padded size: {padded_image.shape[-2]}x{padded_image.shape[-1]}")

    # Load models
    base_model = ALIKED(model_name=model_name, device=device, load_pretrained=True)
    base_model.eval()
    pytorch_model = ALIKEDDenseONNX(base_model)
    pytorch_model.to(device)
    pytorch_model.eval()

    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    # Run inference
    with torch.no_grad():
        pt_feature_map, pt_score_map = pytorch_model(padded_image)

    onnx_inputs = {'image': padded_image.cpu().numpy()}
    onnx_outputs = ort_session.run(None, onnx_inputs)
    onnx_feature_map = torch.from_numpy(onnx_outputs[0])
    onnx_score_map = torch.from_numpy(onnx_outputs[1])

    # Compare
    feature_diff = torch.abs(pt_feature_map.cpu() - onnx_feature_map).max().item()
    score_diff = torch.abs(pt_score_map.cpu() - onnx_score_map).max().item()

    print(f"  Feature map max diff: {feature_diff:.6e}")
    print(f"  Score map max diff: {score_diff:.6e}")

    # Unpad and show score map stats
    pt_score_unpadded = unpad(pt_score_map, padding)
    print(f"  Score map stats (unpadded):")
    print(f"    Min: {pt_score_unpadded.min().item():.4f}")
    print(f"    Max: {pt_score_unpadded.max().item():.4f}")
    print(f"    Mean: {pt_score_unpadded.mean().item():.4f}")

    # Count keypoints above threshold
    n_keypoints = (pt_score_unpadded > 0.2).sum().item()
    print(f"    Keypoints (score > 0.2): {n_keypoints}")


def main():
    parser = argparse.ArgumentParser(description='Validate ALIKED ONNX export')
    parser.add_argument('--onnx', type=str, required=True,
                        help='Path to ONNX model')
    parser.add_argument('--model', type=str, default='aliked-n32',
                        choices=list(ALIKED_CFGS.keys()),
                        help='Model variant')
    parser.add_argument('--tolerance', type=float, default=1e-4,
                        help='Maximum allowed difference')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device for PyTorch model')
    parser.add_argument('--image', type=str, default=None,
                        help='Optional test image path')

    args = parser.parse_args()

    if not os.path.exists(args.onnx):
        print(f"Error: ONNX file not found: {args.onnx}")
        sys.exit(1)

    # Run validation with random inputs
    passed = validate_onnx(
        onnx_path=args.onnx,
        model_name=args.model,
        tolerance=args.tolerance,
        device=args.device,
    )

    # Run on real image if provided
    if args.image and os.path.exists(args.image):
        run_inference_comparison(
            onnx_path=args.onnx,
            image_path=args.image,
            model_name=args.model,
            device=args.device,
        )

    print("\n" + "="*50)
    if passed:
        print("VALIDATION PASSED")
    else:
        print("VALIDATION FAILED")
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
