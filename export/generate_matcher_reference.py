#!/usr/bin/env python3
"""
Brute-Force Matcher Reference Data Generator

Generates reference data for C++ validation by running the PyTorch matcher
on test descriptor pairs and saving the results.

Usage:
    python export/generate_matcher_reference.py --output cpp_test/data/matcher_refs/
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from export.brute_force_matcher import BruteForceMatcher


def generate_matcher_reference(
    output_dir: str = 'cpp_test/data/matcher_refs',
    seed: int = 42,
):
    """
    Generate reference data for C++ matcher validation.

    Creates multiple test cases with different:
    - Descriptor sizes (N1, N2)
    - Descriptor dimensions
    - Matching parameters (min_cossim, max_ratio, cross_check)

    Args:
        output_dir: Directory to save reference data
        seed: Random seed for reproducibility

    Returns:
        List of generated reference file paths
    """
    os.makedirs(output_dir, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    matcher = BruteForceMatcher()

    reference_paths = []

    # Test configurations: (N1, N2, dim, name)
    size_configs = [
        (100, 80, 128, "standard"),
        (50, 50, 128, "equal"),
        (200, 150, 128, "large"),
        (20, 100, 128, "asymmetric"),
        (100, 80, 64, "dim64"),
        (100, 80, 256, "dim256"),
    ]

    # Parameter configurations: (min_cossim, max_ratio, cross_check, name)
    param_configs = [
        (0.0, 0.0, 0, "no_filter"),
        (0.5, 0.0, 0, "cossim_only"),
        (0.0, 0.8, 0, "ratio_only"),
        (0.0, 0.0, 1, "crosscheck_only"),
        (0.5, 0.8, 1, "all_filters"),
        (0.7, 0.9, 0, "relaxed"),
        (0.3, 0.6, 1, "strict"),
    ]

    for n1, n2, dim, size_name in size_configs:
        # Generate random normalized descriptors
        descs1 = torch.randn(n1, dim)
        descs1 = descs1 / descs1.norm(dim=1, keepdim=True)
        descs2 = torch.randn(n2, dim)
        descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

        # Make some descriptors similar for testing
        n_similar = min(15, n1, n2)
        descs2[:n_similar] = descs1[:n_similar] + 0.1 * torch.randn(n_similar, dim)
        descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

        for min_cossim, max_ratio, cross_check, param_name in param_configs:
            # Run matcher
            idx0, idx1, scores = matcher(
                descs1, descs2,
                torch.tensor(min_cossim, dtype=torch.float32),
                torch.tensor(max_ratio, dtype=torch.float32),
                torch.tensor(cross_check, dtype=torch.int64),
            )

            # Save reference
            ref_name = f"matcher_ref_{size_name}_{param_name}.npz"
            ref_path = os.path.join(output_dir, ref_name)

            np.savez(
                ref_path,
                # Input descriptors
                descs1=descs1.numpy().astype(np.float32),
                descs2=descs2.numpy().astype(np.float32),
                # Matching parameters
                min_cossim=np.array(min_cossim, dtype=np.float32),
                max_ratio=np.array(max_ratio, dtype=np.float32),
                cross_check=np.array(cross_check, dtype=np.float32),  # Store as float32 for C++ compatibility
                # Expected outputs (store as float32 for C++ NpzReader compatibility)
                idx0=idx0.numpy().astype(np.float32),
                idx1=idx1.numpy().astype(np.float32),
                scores=scores.numpy().astype(np.float32),
                num_matches=np.array(len(idx0), dtype=np.float32),
            )

            print(f"  Generated: {ref_name} (N1={n1}, N2={n2}, dim={dim}, matches={len(idx0)})")
            reference_paths.append(ref_path)

    return reference_paths


def generate_specific_test_cases(output_dir: str = 'cpp_test/data/matcher_refs'):
    """Generate specific test cases for edge conditions."""

    os.makedirs(output_dir, exist_ok=True)
    matcher = BruteForceMatcher()

    # Test case 1: Identical descriptors (should all match with cross-check)
    print("\n  Generating identical descriptors test...")
    n, dim = 20, 128
    descs = torch.randn(n, dim)
    descs = descs / descs.norm(dim=1, keepdim=True)

    idx0, idx1, scores = matcher(
        descs, descs.clone(),
        torch.tensor(0.99), torch.tensor(0.0), torch.tensor(1)
    )

    np.savez(
        os.path.join(output_dir, "matcher_ref_identical.npz"),
        descs1=descs.numpy().astype(np.float32),
        descs2=descs.numpy().astype(np.float32),
        min_cossim=np.array(0.99, dtype=np.float32),
        max_ratio=np.array(0.0, dtype=np.float32),
        cross_check=np.array(1, dtype=np.float32),
        idx0=idx0.numpy().astype(np.float32),
        idx1=idx1.numpy().astype(np.float32),
        scores=scores.numpy().astype(np.float32),
        num_matches=np.array(len(idx0), dtype=np.float32),
    )
    print(f"    matches: {len(idx0)} (expected: {n})")

    # Test case 2: Single descriptor each
    print("\n  Generating single descriptor test...")
    descs1 = torch.randn(1, 128)
    descs1 = descs1 / descs1.norm(dim=1, keepdim=True)
    descs2 = torch.randn(1, 128)
    descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

    idx0, idx1, scores = matcher(
        descs1, descs2,
        torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0)
    )

    np.savez(
        os.path.join(output_dir, "matcher_ref_single.npz"),
        descs1=descs1.numpy().astype(np.float32),
        descs2=descs2.numpy().astype(np.float32),
        min_cossim=np.array(0.0, dtype=np.float32),
        max_ratio=np.array(0.0, dtype=np.float32),
        cross_check=np.array(0, dtype=np.float32),
        idx0=idx0.numpy().astype(np.float32),
        idx1=idx1.numpy().astype(np.float32),
        scores=scores.numpy().astype(np.float32),
        num_matches=np.array(len(idx0), dtype=np.float32),
    )
    print(f"    matches: {len(idx0)}")

    # Test case 3: Orthogonal descriptors (low similarity)
    print("\n  Generating orthogonal descriptors test...")
    dim = 128
    n = 10
    # Create orthogonal-ish descriptors by using different random seeds
    torch.manual_seed(100)
    descs1 = torch.randn(n, dim)
    descs1 = descs1 / descs1.norm(dim=1, keepdim=True)
    torch.manual_seed(200)
    descs2 = torch.randn(n, dim)
    descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

    # Test with high threshold (should get no matches)
    idx0, idx1, scores = matcher(
        descs1, descs2,
        torch.tensor(0.8), torch.tensor(0.0), torch.tensor(0)
    )

    np.savez(
        os.path.join(output_dir, "matcher_ref_orthogonal.npz"),
        descs1=descs1.numpy().astype(np.float32),
        descs2=descs2.numpy().astype(np.float32),
        min_cossim=np.array(0.8, dtype=np.float32),
        max_ratio=np.array(0.0, dtype=np.float32),
        cross_check=np.array(0, dtype=np.float32),
        idx0=idx0.numpy().astype(np.float32),
        idx1=idx1.numpy().astype(np.float32),
        scores=scores.numpy().astype(np.float32),
        num_matches=np.array(len(idx0), dtype=np.float32),
    )
    print(f"    matches: {len(idx0)} (expected: ~0)")


def main():
    parser = argparse.ArgumentParser(description='Generate matcher reference data')
    parser.add_argument('--output', type=str, default='cpp_test/data/matcher_refs',
                        help='Output directory for references')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    print("Generating matcher reference data...")
    print(f"Output directory: {args.output}")

    # Generate main test cases
    ref_paths = generate_matcher_reference(
        output_dir=args.output,
        seed=args.seed,
    )

    # Generate edge case test cases
    generate_specific_test_cases(output_dir=args.output)

    print(f"\nGenerated {len(ref_paths) + 3} reference files")
    print(f"Output directory: {args.output}")


if __name__ == '__main__':
    main()
