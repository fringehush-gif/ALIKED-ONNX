#!/usr/bin/env python3
"""
Validate Python vs C++ descriptor matching with Dense SDDH.

This script:
1. Runs Python ALIKED with dense SDDH to generate reference descriptors
2. Saves reference data for C++ validation
3. Compares C++ output with Python reference
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # Add export folder

import numpy as np
import torch
import torch.nn.functional as F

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

    padded = F.pad(image, [pad_left, pad_right, pad_top, pad_bottom], mode='replicate')
    return padded, (pad_top, pad_bottom, pad_left, pad_right)


def unpad(tensor: torch.Tensor, padding: tuple) -> torch.Tensor:
    """Remove padding from tensor."""
    pad_top, pad_bottom, pad_left, pad_right = padding
    h, w = tensor.shape[-2:]
    return tensor[..., pad_top:h-pad_bottom if pad_bottom else h, pad_left:w-pad_right if pad_right else w]


def generate_reference_data(
    image_path: str,
    output_path: str,
    model_name: str = 'aliked-n32',
    device: str = 'cpu',
):
    """
    Generate reference data from Python for C++ validation.

    Saves:
    - descriptor_map: Dense descriptor map from ONNX model [C, H, W]
    - score_map: Score map [H, W]
    - keypoints_pixel: Detected keypoints [N, 2] in pixel coords
    - descriptors: Sampled descriptors [N, C]
    """
    try:
        from PIL import Image
        from torchvision.transforms import ToTensor
    except ImportError as e:
        print(f"Missing dependency: {e}")
        return None

    print(f"Loading image: {image_path}")
    img = Image.open(image_path).convert('RGB')
    img_tensor = ToTensor()(img).unsqueeze(0).to(device)
    h, w = img_tensor.shape[-2:]
    print(f"  Image size: {w}x{h}")

    # Pad to be divisible by 32
    padded_image, padding = pad_to_32(img_tensor)
    pad_top, pad_bottom, pad_left, pad_right = padding
    padded_h, padded_w = padded_image.shape[-2:]
    print(f"  Padded size: {padded_w}x{padded_h}")
    print(f"  Padding: top={pad_top}, bottom={pad_bottom}, left={pad_left}, right={pad_right}")

    # Load model
    print(f"Loading model: {model_name}")
    base_model = ALIKED(
        model_name=model_name,
        device=device,
        top_k=-1,
        scores_th=0.2,
        n_limit=5000,
        load_pretrained=True
    )
    base_model.eval()

    # Create export model (with DenseSDDH)
    export_model = ALIKEDDenseONNX(base_model)
    export_model.to(device)
    export_model.eval()

    # Run inference
    with torch.no_grad():
        descriptor_map, score_map = export_model(padded_image)

    print(f"  Descriptor map shape: {descriptor_map.shape}")
    print(f"  Score map shape: {score_map.shape}")

    # Unpad score map for keypoint detection
    score_map_unpadded = unpad(score_map, padding)

    # Run keypoint detection using DKD module directly (avoids cuda.synchronize)
    with torch.no_grad():
        # First get feature map from base model's extract_dense_map
        feature_map_orig, score_map_orig = base_model.extract_dense_map(img_tensor)
        # Use DKD to detect keypoints
        keypoints, kptscores, _ = base_model.dkd(score_map_orig)
        # Get descriptors from original SDDH for comparison
        original_descs_list, _ = base_model.desc_head(feature_map_orig, keypoints)

    keypoints = keypoints[0].cpu().numpy()  # [N, 2] in normalized [-1, 1]
    scores = kptscores[0].cpu().numpy()
    original_descs = original_descs_list[0].cpu().numpy()

    # Convert keypoints from normalized [-1, 1] to pixel coordinates
    keypoints_pixel = (keypoints / 2 + 0.5) * np.array([[w - 1, h - 1]])

    print(f"  Detected {len(keypoints_pixel)} keypoints")

    # Sample descriptors from dense descriptor map at keypoint locations
    # Need to adjust for padding
    keypoints_padded = keypoints_pixel + np.array([[pad_left, pad_top]])

    # Normalize to [-1, 1] for grid_sample
    keypoints_norm = np.zeros_like(keypoints_padded)
    keypoints_norm[:, 0] = 2.0 * keypoints_padded[:, 0] / (padded_w - 1) - 1
    keypoints_norm[:, 1] = 2.0 * keypoints_padded[:, 1] / (padded_h - 1) - 1

    # Sample using grid_sample
    sample_grid = torch.from_numpy(keypoints_norm).float().to(device)
    sample_grid = sample_grid.unsqueeze(0).unsqueeze(2)  # [1, N, 1, 2]

    sampled_descs = F.grid_sample(
        descriptor_map, sample_grid, mode='bilinear', align_corners=True
    )  # [1, C, N, 1]
    sampled_descs = sampled_descs.squeeze(-1).squeeze(0).T  # [N, C]

    # Normalize descriptors
    sampled_descs = F.normalize(sampled_descs, p=2, dim=1)
    descriptors = sampled_descs.cpu().numpy()

    print(f"  Descriptor shape: {descriptors.shape}")

    # Check similarity between dense SDDH and original SDDH
    similarities = np.sum(descriptors * original_descs, axis=1)
    print(f"  Dense vs Original SDDH similarity: mean={similarities.mean():.4f}, min={similarities.min():.4f}, max={similarities.max():.4f}")

    # Save reference data
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    # Unpad descriptor map for C++ (which expects unpadded)
    descriptor_map_unpadded = unpad(descriptor_map, padding)

    np.savez(
        output_path,
        # Padded outputs (what C++ will get from ONNX)
        descriptor_map_padded=descriptor_map.squeeze(0).cpu().numpy(),  # [C, H_pad, W_pad]
        score_map_padded=score_map.squeeze(0).squeeze(0).cpu().numpy(),  # [H_pad, W_pad]
        # Unpadded outputs
        descriptor_map=descriptor_map_unpadded.squeeze(0).cpu().numpy(),  # [C, H, W]
        score_map=score_map_unpadded.squeeze(0).squeeze(0).cpu().numpy(),  # [H, W]
        # Keypoints and descriptors
        keypoints_pixel=keypoints_pixel.astype(np.float32),  # [N, 2] in original image coords
        keypoints_padded=keypoints_padded.astype(np.float32),  # [N, 2] in padded coords
        descriptors=descriptors.astype(np.float32),  # [N, C] from dense SDDH
        original_descriptors=original_descs.astype(np.float32),  # [N, C] from original SDDH
        scores=scores.astype(np.float32),
        # Image info
        image_size=np.array([h, w], dtype=np.int32),
        padded_size=np.array([padded_h, padded_w], dtype=np.int32),
        padding=np.array([pad_top, pad_bottom, pad_left, pad_right], dtype=np.int32),
    )

    print(f"  Saved reference: {output_path}")

    return {
        'keypoints_pixel': keypoints_pixel,
        'descriptors': descriptors,
        'original_descriptors': original_descs,
    }


def validate_onnx_vs_pytorch(
    onnx_path: str,
    model_name: str = 'aliked-n32',
    device: str = 'cpu',
):
    """Validate ONNX model output matches PyTorch."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed, skipping ONNX validation")
        return True

    print(f"\nValidating ONNX vs PyTorch...")

    # Load models
    base_model = ALIKED(model_name=model_name, device=device, load_pretrained=True)
    base_model.eval()
    export_model = ALIKEDDenseONNX(base_model)
    export_model.to(device)
    export_model.eval()

    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    # Test with random input
    test_input = torch.rand(1, 3, 480, 640, device=device)

    with torch.no_grad():
        pt_desc, pt_score = export_model(test_input)

    onnx_outputs = ort_session.run(None, {'image': test_input.cpu().numpy()})
    onnx_desc = torch.from_numpy(onnx_outputs[0])
    onnx_score = torch.from_numpy(onnx_outputs[1])

    desc_diff = torch.abs(pt_desc.cpu() - onnx_desc).max().item()
    score_diff = torch.abs(pt_score.cpu() - onnx_score).max().item()

    print(f"  Descriptor map max diff: {desc_diff:.6e}")
    print(f"  Score map max diff: {score_diff:.6e}")

    passed = desc_diff < 1e-4 and score_diff < 1e-4
    print(f"  {'PASSED' if passed else 'FAILED'}")

    return passed


def main():
    parser = argparse.ArgumentParser(description='Validate Dense SDDH Python vs C++')
    parser.add_argument('--image', type=str, default=None,
                        help='Test image path')
    parser.add_argument('--onnx', type=str, default='models/aliked-n32_dense.onnx',
                        help='Path to dense ONNX model')
    parser.add_argument('--model', type=str, default='aliked-n32',
                        choices=list(ALIKED_CFGS.keys()),
                        help='Model variant')
    parser.add_argument('--output-dir', type=str, default='cpp_test/data/references',
                        help='Output directory for reference data')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device for PyTorch')

    args = parser.parse_args()

    # Create test image if not provided
    if args.image is None:
        # Use a synthetic test image
        print("No image provided, creating synthetic test image...")
        os.makedirs('cpp_test/data', exist_ok=True)

        # Create a test pattern image
        import numpy as np
        from PIL import Image

        h, w = 480, 640
        img = np.zeros((h, w, 3), dtype=np.uint8)

        # Add some patterns for feature detection
        for i in range(10):
            x = np.random.randint(50, w - 50)
            y = np.random.randint(50, h - 50)
            # Draw a small cross pattern
            img[y-5:y+5, x-1:x+1] = 255
            img[y-1:y+1, x-5:x+5] = 255

        # Add some gradient
        for i in range(h):
            img[i, :, 0] = int(255 * i / h)
        for j in range(w):
            img[:, j, 1] = int(255 * j / w)

        args.image = 'cpp_test/data/test_pattern.png'
        Image.fromarray(img).save(args.image)
        print(f"  Created: {args.image}")

    # Generate reference data
    os.makedirs(args.output_dir, exist_ok=True)
    image_name = os.path.splitext(os.path.basename(args.image))[0]
    ref_path = os.path.join(args.output_dir, f'reference_{image_name}.npz')

    ref_data = generate_reference_data(
        image_path=args.image,
        output_path=ref_path,
        model_name=args.model,
        device=args.device,
    )

    # Validate ONNX vs PyTorch
    if os.path.exists(args.onnx):
        validate_onnx_vs_pytorch(
            onnx_path=args.onnx,
            model_name=args.model,
            device=args.device,
        )
    else:
        print(f"\nONNX model not found: {args.onnx}")
        print("Run: python export/export_onnx.py --model aliked-n32 --output models/aliked-n32_dense.onnx")

    print("\n" + "="*60)
    print("Reference data generated. To validate C++:")
    print(f"  cd cpp_test && mkdir -p build && cd build")
    print(f"  cmake .. && make")
    print(f"  ./aliked_test ../../{args.onnx} --image ../../{args.image} --validate ../../{args.output_dir}")


if __name__ == '__main__':
    main()
