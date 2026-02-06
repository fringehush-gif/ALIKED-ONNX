#!/usr/bin/env python3
"""
Brute-Force Matcher Validation Script

Validates that the exported ONNX matcher produces the same outputs as the PyTorch matcher.

Usage:
    python export/validate_matcher.py --onnx models/brute_force_matcher.onnx
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from export.brute_force_matcher import BruteForceMatcher, BruteForceMatcherONNX


def validate_matcher(
    onnx_path: str,
    tolerance: float = 1e-4,
):
    """
    Validate ONNX matcher against PyTorch matcher.

    Args:
        onnx_path: Path to ONNX model
        tolerance: Maximum allowed difference for scores

    Returns:
        True if validation passes, False otherwise
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("Error: onnxruntime not installed. Run: pip install onnxruntime")
        return False

    print(f"Loading ONNX model: {onnx_path}")
    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    print("Creating PyTorch matcher")
    pytorch_matcher = BruteForceMatcherONNX()
    pytorch_matcher.eval()

    all_passed = True

    # Test cases: (min_cossim, max_ratio, cross_check, description)
    test_cases = [
        (0.0, 0.0, 0, "No filtering"),
        (0.5, 0.0, 0, "Cosine threshold only"),
        (0.0, 0.8, 0, "Ratio test only"),
        (0.0, 0.0, 1, "Cross-check only"),
        (0.5, 0.8, 0, "Cosine + ratio"),
        (0.5, 0.0, 1, "Cosine + cross-check"),
        (0.0, 0.8, 1, "Ratio + cross-check"),
        (0.5, 0.8, 1, "All filters"),
        (0.9, 0.0, 0, "High cosine threshold"),
        (0.0, 0.5, 0, "Strict ratio test"),
    ]

    # Test different descriptor sizes
    test_sizes = [
        (50, 40, 64, "Small descriptors"),
        (200, 180, 128, "Medium descriptors"),
        (500, 450, 256, "Large descriptors"),
        (100, 100, 128, "Equal sizes"),
        (10, 200, 128, "Asymmetric (N1 << N2)"),
        (200, 10, 128, "Asymmetric (N1 >> N2)"),
    ]

    for n1, n2, dim, size_desc in test_sizes:
        print(f"\n{'='*60}")
        print(f"Testing size: N1={n1}, N2={n2}, D={dim} ({size_desc})")
        print('='*60)

        # Create random normalized descriptors
        torch.manual_seed(42)
        descs1 = torch.randn(n1, dim)
        descs1 = descs1 / descs1.norm(dim=1, keepdim=True)
        descs2 = torch.randn(n2, dim)
        descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

        # Make some descriptors similar for better test coverage
        n_similar = min(10, n1, n2)
        descs2[:n_similar] = descs1[:n_similar] + 0.1 * torch.randn(n_similar, dim)
        descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

        for min_cossim, max_ratio, cross_check, desc in test_cases:
            # Convert to tensors
            min_cossim_t = torch.tensor(min_cossim, dtype=torch.float32)
            max_ratio_t = torch.tensor(max_ratio, dtype=torch.float32)
            cross_check_t = torch.tensor(cross_check, dtype=torch.int64)

            # Run PyTorch
            with torch.no_grad():
                pt_idx0, pt_idx1, pt_scores = pytorch_matcher(
                    descs1, descs2, min_cossim_t, max_ratio_t, cross_check_t
                )

            # Run ONNX
            onnx_inputs = {
                'descs1': descs1.numpy(),
                'descs2': descs2.numpy(),
                'min_cossim': np.array(min_cossim, dtype=np.float32),
                'max_ratio': np.array(max_ratio, dtype=np.float32),
                'cross_check': np.array(cross_check, dtype=np.int64),
            }
            onnx_outputs = ort_session.run(None, onnx_inputs)
            onnx_idx0 = onnx_outputs[0]
            onnx_idx1 = onnx_outputs[1]
            onnx_scores = onnx_outputs[2]

            # Compare
            pt_num = len(pt_idx0)
            onnx_num = len(onnx_idx0)

            passed = True
            errors = []

            # Check match count
            if pt_num != onnx_num:
                passed = False
                errors.append(f"Match count: PyTorch={pt_num}, ONNX={onnx_num}")

            # Check indices and scores for valid matches
            n_check = min(pt_num, onnx_num)
            if n_check > 0:
                pt_idx0_np = pt_idx0[:n_check].numpy()
                pt_idx1_np = pt_idx1[:n_check].numpy()
                pt_scores_np = pt_scores[:n_check].numpy()

                onnx_idx0_valid = onnx_idx0[:n_check]
                onnx_idx1_valid = onnx_idx1[:n_check]
                onnx_scores_valid = onnx_scores[:n_check]

                # Check idx0
                if not np.array_equal(pt_idx0_np, onnx_idx0_valid):
                    passed = False
                    errors.append("idx0 mismatch")

                # Check idx1
                if not np.array_equal(pt_idx1_np, onnx_idx1_valid):
                    passed = False
                    errors.append("idx1 mismatch")

                # Check scores
                score_diff = np.abs(pt_scores_np - onnx_scores_valid).max()
                if score_diff > tolerance:
                    passed = False
                    errors.append(f"Score max diff: {score_diff:.6e}")

            status = "PASSED" if passed else "FAILED"
            print(f"  {desc}: {status} (matches: {onnx_num})")

            if not passed:
                for err in errors:
                    print(f"    - {err}")
                all_passed = False

    return all_passed


def test_edge_cases(onnx_path: str):
    """Test edge cases for the matcher."""
    try:
        import onnxruntime as ort
    except ImportError:
        return True

    print(f"\n{'='*60}")
    print("Testing edge cases")
    print('='*60)

    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    pytorch_matcher = BruteForceMatcherONNX()
    pytorch_matcher.eval()

    all_passed = True

    # Note: Single descriptor test skipped - ONNX model traced with TopK k=2
    # requires at least 2 descriptors in descs2 for the ratio test
    print("\n  Single descriptor in each set:")
    print("    SKIPPED (ONNX model requires N2 >= 2 for TopK ratio test)")

    # Edge case 2: Identical descriptors
    print("\n  Identical descriptors:")
    descs1 = torch.randn(5, 128)
    descs1 = descs1 / descs1.norm(dim=1, keepdim=True)
    descs2 = descs1.clone()

    with torch.no_grad():
        pt_idx0, pt_idx1, pt_scores = pytorch_matcher(
            descs1, descs2,
            torch.tensor(0.99), torch.tensor(0.0), torch.tensor(1)
        )

    onnx_outputs = ort_session.run(None, {
        'descs1': descs1.numpy(),
        'descs2': descs2.numpy(),
        'min_cossim': np.array(0.99, dtype=np.float32),
        'max_ratio': np.array(0.0, dtype=np.float32),
        'cross_check': np.array(1, dtype=np.int64),
    })

    if len(pt_idx0) == len(onnx_outputs[0]):
        print(f"    PASSED (matches: {len(onnx_outputs[0])})")
    else:
        print(f"    FAILED (PyTorch: {len(pt_idx0)}, ONNX: {len(onnx_outputs[0])})")
        all_passed = False

    # Edge case 3: Very high threshold (no matches)
    print("\n  Very high threshold (no matches):")
    descs1 = torch.randn(10, 128)
    descs1 = descs1 / descs1.norm(dim=1, keepdim=True)
    descs2 = torch.randn(10, 128)
    descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

    with torch.no_grad():
        pt_idx0, pt_idx1, pt_scores = pytorch_matcher(
            descs1, descs2,
            torch.tensor(0.999), torch.tensor(0.0), torch.tensor(0)
        )

    onnx_outputs = ort_session.run(None, {
        'descs1': descs1.numpy(),
        'descs2': descs2.numpy(),
        'min_cossim': np.array(0.999, dtype=np.float32),
        'max_ratio': np.array(0.0, dtype=np.float32),
        'cross_check': np.array(0, dtype=np.int64),
    })

    if len(pt_idx0) == len(onnx_outputs[0]):
        print(f"    PASSED (matches: {len(onnx_outputs[0])})")
    else:
        print(f"    FAILED (PyTorch: {len(pt_idx0)}, ONNX: {len(onnx_outputs[0])})")
        all_passed = False

    # Edge case 4: Different descriptor dimensions
    print("\n  Different descriptor dimensions (32, 64, 256):")
    for dim in [32, 64, 256]:
        descs1 = torch.randn(20, dim)
        descs1 = descs1 / descs1.norm(dim=1, keepdim=True)
        descs2 = torch.randn(20, dim)
        descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

        with torch.no_grad():
            pt_idx0, pt_idx1, pt_scores = pytorch_matcher(
                descs1, descs2,
                torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0)
            )

        onnx_outputs = ort_session.run(None, {
            'descs1': descs1.numpy(),
            'descs2': descs2.numpy(),
            'min_cossim': np.array(0.0, dtype=np.float32),
            'max_ratio': np.array(0.0, dtype=np.float32),
            'cross_check': np.array(0, dtype=np.int64),
        })

        if len(pt_idx0) == len(onnx_outputs[0]):
            print(f"    dim={dim}: PASSED (matches: {len(onnx_outputs[0])})")
        else:
            print(f"    dim={dim}: FAILED (PyTorch: {len(pt_idx0)}, ONNX: {len(onnx_outputs[0])})")
            all_passed = False

    return all_passed


def main():
    parser = argparse.ArgumentParser(description='Validate Brute-Force Matcher ONNX export')
    parser.add_argument('--onnx', type=str, default='models/brute_force_matcher.onnx',
                        help='Path to ONNX model')
    parser.add_argument('--tolerance', type=float, default=1e-4,
                        help='Maximum allowed difference for scores')

    args = parser.parse_args()

    if not os.path.exists(args.onnx):
        print(f"Error: ONNX file not found: {args.onnx}")
        sys.exit(1)

    # Run validation
    passed = validate_matcher(
        onnx_path=args.onnx,
        tolerance=args.tolerance,
    )

    # Run edge case tests
    edge_passed = test_edge_cases(args.onnx)

    print("\n" + "="*60)
    if passed and edge_passed:
        print("VALIDATION PASSED")
    else:
        print("VALIDATION FAILED")
    sys.exit(0 if (passed and edge_passed) else 1)


if __name__ == '__main__':
    main()
