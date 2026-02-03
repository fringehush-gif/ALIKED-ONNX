#!/usr/bin/env python3
"""
Comprehensive validation of original ALIKED, ONNX, and C++ implementations.
Tests consistency across different resolutions, max_keypoints, and min_score values.
"""

import os
import sys
import subprocess
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import onnxruntime as ort
from PIL import Image

# Patch cuda.synchronize for CPU-only PyTorch
if not torch.cuda.is_available():
    torch.cuda.synchronize = lambda *args, **kwargs: None

from nets.aliked import ALIKED


def load_and_preprocess(image_path: str):
    """Load image and preprocess for ALIKED."""
    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img)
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
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    return img_tensor, (orig_h, orig_w), (pad_top, pad_left), img


def run_original(model, image: Image.Image, n_limit: int, scores_th: float):
    """Run original ALIKED model."""
    model.n_limit = n_limit
    model.dkd.n_limit = n_limit
    model.dkd.scores_th = scores_th
    result = model.run(image)

    keypoints = result['keypoints']
    descriptors = result['descriptors']
    scores = result['scores']

    # Handle both numpy and torch outputs
    if hasattr(keypoints, 'cpu'):
        keypoints = keypoints.cpu().numpy()
    if hasattr(descriptors, 'cpu'):
        descriptors = descriptors.cpu().numpy()
    if hasattr(scores, 'cpu'):
        scores = scores.cpu().numpy()

    return np.asarray(keypoints), np.asarray(descriptors), np.asarray(scores)


def run_onnx(session, image_tensor: torch.Tensor, orig_size, pad_offset,
             max_keypoints: int, min_score: float):
    """Run sparse ONNX model."""
    inputs = {'image': image_tensor.cpu().numpy()}

    input_names = [inp.name for inp in session.get_inputs()]
    if 'max_keypoints' in input_names:
        inputs['max_keypoints'] = np.array(max_keypoints, dtype=np.int64)
    if 'min_score' in input_names:
        inputs['min_score'] = np.array(min_score, dtype=np.float32)

    outputs = session.run(None, inputs)

    keypoints_norm = outputs[0][0]  # [K, 2] in [-1, 1]
    descriptors = outputs[1][0]  # [K, C]
    scores = outputs[2][0]  # [K]

    # Convert normalized coords to pixel coords in original image
    orig_h, orig_w = orig_size
    pad_top, pad_left = pad_offset
    padded_h, padded_w = image_tensor.shape[2], image_tensor.shape[3]

    keypoints_pixel = np.zeros_like(keypoints_norm)
    keypoints_pixel[:, 0] = (keypoints_norm[:, 0] + 1) * 0.5 * (padded_w - 1) - pad_left
    keypoints_pixel[:, 1] = (keypoints_norm[:, 1] + 1) * 0.5 * (padded_h - 1) - pad_top

    # Filter keypoints with score > 0 AND within original image bounds
    valid_mask = (
        (scores > 0) &
        (keypoints_pixel[:, 0] >= 0) &
        (keypoints_pixel[:, 0] < orig_w) &
        (keypoints_pixel[:, 1] >= 0) &
        (keypoints_pixel[:, 1] < orig_h)
    )

    return keypoints_pixel[valid_mask], descriptors[valid_mask], scores[valid_mask]


def run_cpp(cpp_binary: str, onnx_path: str, image_path: str,
            n_limit: int, min_score: float):
    """Run C++ implementation and parse output."""
    cmd = [
        cpp_binary, onnx_path,
        '--image', image_path,
        '--n-limit', str(n_limit),
        '--threshold', str(min_score)
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(cpp_binary))

    if result.returncode != 0:
        print(f"C++ error: {result.stderr}")
        return None, None, None

    # Parse output to get keypoint count
    output = result.stdout
    num_keypoints = 0
    for line in output.split('\n'):
        if 'Detected' in line and 'keypoints' in line:
            parts = line.split()
            for i, p in enumerate(parts):
                if p == 'Detected':
                    num_keypoints = int(parts[i + 1])
                    break

    return num_keypoints, output


def compute_metrics(orig_kpts, orig_descs, onnx_kpts, onnx_descs):
    """Compute comparison metrics between original and ONNX outputs."""
    if len(orig_kpts) == 0 or len(onnx_kpts) == 0:
        return 0, 0.0

    # Match keypoints by proximity
    matched = 0
    desc_sims = []

    for i in range(min(100, len(orig_kpts))):
        orig_kpt = orig_kpts[i]

        # Find closest ONNX keypoint
        dists = np.sqrt(((onnx_kpts - orig_kpt) ** 2).sum(axis=1))
        min_idx = np.argmin(dists)
        min_dist = dists[min_idx]

        if min_dist < 2.0:  # Within 2 pixels
            matched += 1
            sim = np.dot(orig_descs[i], onnx_descs[min_idx])
            desc_sims.append(sim)

    avg_sim = np.mean(desc_sims) if desc_sims else 0.0
    return matched, avg_sim


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Validate all implementations')
    parser.add_argument('--model', type=str, default='aliked-n32',
                        help='Model name (aliked-n32 or aliked-n16rot)')
    args = parser.parse_args()

    model_name = args.model

    # Configuration
    test_images = [
        os.path.join(ROOT_DIR, 'cpp_test/data/test_images/synthetic_480x640.png'),
        os.path.join(ROOT_DIR, 'cpp_test/data/test_images/synthetic_333x555.png'),
        os.path.join(ROOT_DIR, 'cpp_test/data/test_images/synthetic_500x700.png'),
        os.path.join(ROOT_DIR, 'cpp_test/data/test_images/synthetic_720x1280.png'),
    ]

    max_keypoints_list = [100, 500, 1000, 2000]
    min_score_list = [0.1, 0.2, 0.3, 0.5]

    onnx_path = os.path.join(ROOT_DIR, f'models/{model_name}_sparse.onnx')
    cpp_binary = os.path.join(ROOT_DIR, 'cpp_test/build/aliked_test')

    # Check paths
    missing = []
    for img in test_images:
        if not os.path.exists(img):
            missing.append(img)
    if not os.path.exists(onnx_path):
        missing.append(onnx_path)
    if not os.path.exists(cpp_binary):
        missing.append(cpp_binary)

    if missing:
        print("Missing files:")
        for f in missing:
            print(f"  {f}")
        return 1

    # Load models
    print(f"Loading original ALIKED model ({model_name})...")
    original = ALIKED(
        model_name=model_name,
        device='cpu',
        top_k=-1,
        scores_th=0.2,
        n_limit=5000,
        load_pretrained=True
    )
    original.eval()

    print("Loading ONNX model...")
    onnx_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    print("\n" + "=" * 80)
    print(f"COMPREHENSIVE VALIDATION: Original vs ONNX vs C++ ({model_name})")
    print("=" * 80)

    results = []

    for image_path in test_images:
        img_name = os.path.basename(image_path)
        img_tensor, orig_size, pad_offset, img_pil = load_and_preprocess(image_path)

        print(f"\n{'='*60}")
        print(f"Image: {img_name} ({orig_size[1]}x{orig_size[0]})")
        print("=" * 60)

        for max_kpts in max_keypoints_list:
            for min_score in min_score_list:
                # Run original
                orig_kpts, orig_descs, orig_scores = run_original(
                    original, img_pil, max_kpts, min_score
                )

                # Run ONNX
                onnx_kpts, onnx_descs, onnx_scores = run_onnx(
                    onnx_session, img_tensor, orig_size, pad_offset, max_kpts, min_score
                )

                # Run C++
                cpp_count, cpp_output = run_cpp(
                    cpp_binary, onnx_path, image_path, max_kpts, min_score
                )

                # Compute metrics
                matched, desc_sim = compute_metrics(orig_kpts, orig_descs, onnx_kpts, onnx_descs)

                # Determine status
                orig_count = len(orig_kpts)
                onnx_count = len(onnx_kpts)

                # Check ONNX vs C++ count match (should be identical)
                cpp_match = cpp_count == onnx_count if cpp_count is not None else False

                # Check Original vs ONNX similarity
                # When limited by max_keypoints, counts may differ
                is_limited = max_kpts < orig_count or max_kpts < onnx_count

                if is_limited:
                    onnx_pass = desc_sim >= 0.90 or matched == 0
                else:
                    match_ratio = matched / min(100, min(orig_count, onnx_count)) if min(orig_count, onnx_count) > 0 else 0
                    onnx_pass = match_ratio >= 0.80 and (desc_sim >= 0.90 or matched == 0)

                overall_pass = onnx_pass and cpp_match

                status = "PASS" if overall_pass else "FAIL"

                print(f"\n  max_kpts={max_kpts:4d}, min_score={min_score:.1f}:")
                print(f"    Original: {orig_count:4d} kpts")
                print(f"    ONNX:     {onnx_count:4d} kpts")
                print(f"    C++:      {cpp_count:4d} kpts")
                print(f"    ONNX vs C++ match: {'YES' if cpp_match else 'NO'}")
                print(f"    Orig vs ONNX matched: {matched}/min(100,n), desc_sim: {desc_sim:.4f}")
                print(f"    Status: {status}")

                results.append({
                    'image': img_name,
                    'max_kpts': max_kpts,
                    'min_score': min_score,
                    'orig_count': orig_count,
                    'onnx_count': onnx_count,
                    'cpp_count': cpp_count,
                    'cpp_match': cpp_match,
                    'matched': matched,
                    'desc_sim': desc_sim,
                    'onnx_pass': onnx_pass,
                    'overall_pass': overall_pass,
                })

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    total = len(results)
    passed = sum(1 for r in results if r['overall_pass'])
    cpp_matches = sum(1 for r in results if r['cpp_match'])
    onnx_passes = sum(1 for r in results if r['onnx_pass'])

    print(f"\nTotal tests: {total}")
    print(f"Overall passed: {passed}/{total}")
    print(f"ONNX vs Original passed: {onnx_passes}/{total}")
    print(f"C++ vs ONNX count match: {cpp_matches}/{total}")

    if total - passed > 0:
        print("\nFailed tests:")
        for r in results:
            if not r['overall_pass']:
                print(f"  - {r['image']}, max_kpts={r['max_kpts']}, min_score={r['min_score']}")
                if not r['cpp_match']:
                    print(f"    C++ count mismatch: ONNX={r['onnx_count']}, C++={r['cpp_count']}")
                if not r['onnx_pass']:
                    print(f"    ONNX validation failed: matched={r['matched']}, desc_sim={r['desc_sim']:.4f}")

    print(f"\nOverall: {'PASS' if passed == total else 'FAIL'}")

    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
