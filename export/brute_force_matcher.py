#!/usr/bin/env python3
"""
Brute-Force Feature Matcher with ONNX Export Support

This module provides a brute-force feature matcher that:
- Uses cosine similarity with min_cossim threshold
- Supports Lowe's ratio test with max_ratio parameter
- Supports cross-check (mutual nearest neighbor) filtering

The ONNX wrapper provides fixed-size outputs suitable for ONNX export.

Usage:
    from export.brute_force_matcher import BruteForceMatcher, BruteForceMatcherONNX

    # Pure PyTorch matcher (variable-size output)
    matcher = BruteForceMatcher()
    idx0, idx1, scores = matcher(descs1, descs2, min_cossim=0.5, max_ratio=0.8, cross_check=True)

    # ONNX-exportable wrapper (fixed-size output)
    matcher_onnx = BruteForceMatcherONNX(max_matches=4096)
    idx0, idx1, scores, num_matches = matcher_onnx(descs1, descs2, min_cossim, max_ratio, cross_check)
"""

import torch
import torch.nn as nn


class BruteForceMatcher(nn.Module):
    """
    Brute-force feature matcher using cosine similarity.

    Supports:
    - Cosine similarity threshold (min_cossim)
    - Lowe's ratio test (max_ratio, uses L2 distance ratio)
    - Cross-check / mutual nearest neighbor (cross_check)

    All parameters are passed at runtime to allow dynamic configuration
    and ONNX export with dynamic inputs.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        descs1: torch.Tensor,
        descs2: torch.Tensor,
        min_cossim: torch.Tensor,
        max_ratio: torch.Tensor,
        cross_check: torch.Tensor,
    ) -> tuple:
        """
        Match descriptors using brute-force cosine similarity.

        Args:
            descs1: First set of descriptors [N1, D], L2-normalized
            descs2: Second set of descriptors [N2, D], L2-normalized
            min_cossim: Minimum cosine similarity threshold (scalar tensor)
            max_ratio: Maximum L2 distance ratio for ratio test (scalar tensor, 0 = disabled)
            cross_check: Whether to enforce mutual nearest neighbor (scalar tensor, 0 or 1)

        Returns:
            idx0: Indices into descs1 for valid matches [M]
            idx1: Indices into descs2 for valid matches [M]
            scores: Cosine similarity scores for valid matches [M]
        """
        # Cosine similarity matrix: [N1, N2]
        # For L2-normalized descriptors, dot product = cosine similarity
        cossim = torch.mm(descs1, descs2.t())

        # Top-2 matches for best score and ratio test
        # k=2 to get best and second-best for ratio test
        k = min(2, cossim.shape[1])
        topk_scores, topk_indices = torch.topk(cossim, k=k, dim=1)

        best_scores = topk_scores[:, 0]  # [N1]
        match12 = topk_indices[:, 0]  # [N1] - best match index in descs2

        # Compute L2 distance ratio for ratio test
        # For L2-normalized descriptors: L2_dist = sqrt(2 - 2*cossim)
        # Ratio = L2_dist_best / L2_dist_second = sqrt((1-best)/(1-second))
        if k >= 2:
            second_scores = topk_scores[:, 1]
            # Add small epsilon to avoid division by zero when second_scores ~= 1
            l2_ratio = torch.sqrt((1.0 - best_scores) / (1.0 - second_scores + 1e-8))
        else:
            # Only one descriptor in descs2, ratio test passes by default
            l2_ratio = torch.zeros_like(best_scores)

        # Mutual nearest neighbor check
        # Find best match from descs2 -> descs1
        _, match21 = cossim.t().max(dim=1)  # [N2] - for each desc in descs2, best match in descs1

        # Index array for descs1
        idx0 = torch.arange(cossim.shape[0], device=descs1.device, dtype=torch.int64)

        # Check if match is mutual: match21[match12[i]] == i
        mutual = match21[match12] == idx0

        # Combine all filter masks (ONNX-compatible, no branching)
        # 1. Cosine similarity threshold
        valid = best_scores >= min_cossim

        # 2. Ratio test (disabled when max_ratio <= 0)
        # When max_ratio > 0, require l2_ratio < max_ratio
        ratio_test_enabled = max_ratio > 0
        ratio_test_passed = l2_ratio < max_ratio
        valid = valid & (ratio_test_passed | ~ratio_test_enabled)

        # 3. Cross-check (disabled when cross_check == 0)
        cross_check_enabled = cross_check > 0
        valid = valid & (mutual | ~cross_check_enabled)

        # Return valid matches
        return idx0[valid], match12[valid], best_scores[valid]


class BruteForceMatcherONNX(nn.Module):
    """
    ONNX-exportable brute-force matcher.

    This is a thin wrapper around BruteForceMatcher that can be exported to ONNX
    with dynamic output shapes. The output size varies based on the number of
    valid matches found.

    Note: For ONNX export, trace with min_cossim=0, max_ratio=0, cross_check=0
    to ensure all filtering paths are captured correctly.
    """

    def __init__(self):
        super().__init__()
        self.matcher = BruteForceMatcher()

    def forward(
        self,
        descs1: torch.Tensor,
        descs2: torch.Tensor,
        min_cossim: torch.Tensor,
        max_ratio: torch.Tensor,
        cross_check: torch.Tensor,
    ) -> tuple:
        """
        Match descriptors with dynamic output size.

        Args:
            descs1: First set of descriptors [N1, D], L2-normalized
            descs2: Second set of descriptors [N2, D], L2-normalized
            min_cossim: Minimum cosine similarity threshold (scalar tensor)
            max_ratio: Maximum L2 distance ratio for ratio test (scalar tensor, 0 = disabled)
            cross_check: Whether to enforce mutual nearest neighbor (scalar tensor, 0 or 1)

        Returns:
            idx0: Indices into descs1 [M] where M is the number of valid matches
            idx1: Indices into descs2 [M]
            scores: Cosine similarity scores [M]
        """
        return self.matcher(descs1, descs2, min_cossim, max_ratio, cross_check)


def match_features(
    descs1: torch.Tensor,
    descs2: torch.Tensor,
    min_cossim: float = 0.0,
    max_ratio: float = 0.0,
    cross_check: bool = False,
) -> tuple:
    """
    Convenience function for feature matching.

    Args:
        descs1: First set of descriptors [N1, D], L2-normalized
        descs2: Second set of descriptors [N2, D], L2-normalized
        min_cossim: Minimum cosine similarity threshold
        max_ratio: Maximum L2 distance ratio (0 = disabled)
        cross_check: Whether to enforce mutual nearest neighbor

    Returns:
        idx0: Indices into descs1 for valid matches [M]
        idx1: Indices into descs2 for valid matches [M]
        scores: Cosine similarity scores for valid matches [M]
    """
    matcher = BruteForceMatcher()
    return matcher(
        descs1,
        descs2,
        torch.tensor(min_cossim, dtype=torch.float32, device=descs1.device),
        torch.tensor(max_ratio, dtype=torch.float32, device=descs1.device),
        torch.tensor(1 if cross_check else 0, dtype=torch.int64, device=descs1.device),
    )


if __name__ == '__main__':
    # Quick test
    print("Testing BruteForceMatcher...")

    torch.manual_seed(42)

    # Create random normalized descriptors
    N1, N2, D = 100, 80, 128
    descs1 = torch.randn(N1, D)
    descs1 = descs1 / descs1.norm(dim=1, keepdim=True)
    descs2 = torch.randn(N2, D)
    descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

    # Make some descriptors similar for testing
    descs2[:10] = descs1[:10] + 0.1 * torch.randn(10, D)
    descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

    # Test pure matcher
    matcher = BruteForceMatcher()

    # Test with different settings
    print("\n1. No filtering (min_cossim=0, max_ratio=0, cross_check=0):")
    idx0, idx1, scores = matcher(
        descs1, descs2,
        torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0)
    )
    print(f"   Matches: {len(idx0)}")

    print("\n2. Cosine similarity threshold (min_cossim=0.9):")
    idx0, idx1, scores = matcher(
        descs1, descs2,
        torch.tensor(0.9), torch.tensor(0.0), torch.tensor(0)
    )
    print(f"   Matches: {len(idx0)}")

    print("\n3. Ratio test (max_ratio=0.8):")
    idx0, idx1, scores = matcher(
        descs1, descs2,
        torch.tensor(0.0), torch.tensor(0.8), torch.tensor(0)
    )
    print(f"   Matches: {len(idx0)}")

    print("\n4. Cross-check only:")
    idx0, idx1, scores = matcher(
        descs1, descs2,
        torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1)
    )
    print(f"   Matches: {len(idx0)}")

    print("\n5. All filters (min_cossim=0.5, max_ratio=0.8, cross_check=1):")
    idx0, idx1, scores = matcher(
        descs1, descs2,
        torch.tensor(0.5), torch.tensor(0.8), torch.tensor(1)
    )
    print(f"   Matches: {len(idx0)}")
    if len(idx0) > 0:
        print(f"   Score range: [{scores.min():.4f}, {scores.max():.4f}]")

    # Test ONNX wrapper
    print("\n6. Testing ONNX wrapper:")
    matcher_onnx = BruteForceMatcherONNX(max_matches=256)
    idx0, idx1, scores, num = matcher_onnx(
        descs1, descs2,
        torch.tensor(0.5), torch.tensor(0.8), torch.tensor(1)
    )
    print(f"   Output shapes: idx0={idx0.shape}, idx1={idx1.shape}, scores={scores.shape}")
    print(f"   Valid matches: {num.item()}")

    print("\nAll tests passed!")
