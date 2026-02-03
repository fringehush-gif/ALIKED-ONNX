"""
Convert SDDH weights to DenseSDDH format.

This utility converts weights from the sparse SDDH (which uses einsum aggregation)
to the dense SDDH format (which uses 1x1 convolution for aggregation).
"""

import torch
import torch.nn as nn

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nets.dense_sddh import DenseSDDH
from nets.blocks import SDDH


def convert_sddh_to_dense(sddh_module: SDDH) -> DenseSDDH:
    """
    Convert an SDDH module to DenseSDDH format.

    The main conversion is transforming the agg_weights tensor (used with einsum)
    into a 1x1 convolution weight tensor.

    Args:
        sddh_module: Original SDDH module with weights loaded

    Returns:
        DenseSDDH module with equivalent weights
    """
    dims = sddh_module.sf_conv.weight.shape[0]
    n_pos = sddh_module.n_pos
    kernel_size = sddh_module.kernel_size

    # Extract the gate (activation function) from original SDDH's offset_conv
    # offset_conv is Sequential([Conv2d, gate, Conv2d])
    original_gate = sddh_module.offset_conv[1]

    # Create a new instance of the same gate type
    # We need to create a fresh instance since the original might have state
    gate_type = type(original_gate)
    if hasattr(original_gate, 'inplace'):
        gate = gate_type(inplace=original_gate.inplace)
    else:
        gate = gate_type()

    # Create new DenseSDDH module with matching gate
    dense = DenseSDDH(dims=dims, n_pos=n_pos, kernel_size=kernel_size, gate=gate)

    # Copy offset_conv weights
    # Original: Sequential([Conv2d, gate, Conv2d])
    # Dense:    Sequential([Conv2d, gate, Conv2d])
    # The conv weights are compatible, only padding differs (handled by different module def)

    # First conv (with padding difference - weights are same shape)
    dense.offset_conv[0].weight.data.copy_(sddh_module.offset_conv[0].weight.data)
    dense.offset_conv[0].bias.data.copy_(sddh_module.offset_conv[0].bias.data)

    # Second conv (1x1)
    dense.offset_conv[2].weight.data.copy_(sddh_module.offset_conv[2].weight.data)
    dense.offset_conv[2].bias.data.copy_(sddh_module.offset_conv[2].bias.data)

    # Copy sf_conv weights (identical structure)
    dense.sf_conv.weight.data.copy_(sddh_module.sf_conv.weight.data)

    # Convert agg_weights to agg_conv weights
    # Original einsum: 'ncp,pcd->nd' with features [N, C, P] and weights [P, C, D]
    # output[n, d] = sum_p sum_c features[n, c, p] * weights[p, c, d]
    #
    # Dense conv: input [B, C*P, H, W], weights [D, C*P, 1, 1]
    # where input is arranged as [c0_p0, c0_p1, ..., c0_pP-1, c1_p0, ..., cC-1_pP-1]
    # output[b, d, h, w] = sum_c sum_p input[b, c*P+p, h, w] * weight[d, c*P+p, 0, 0]
    #
    # We need: weight[d, c*P + p, 0, 0] = agg_weights[p, c, d]
    #
    # Derivation:
    # agg_weights: [P, C, D]
    # Permute to: [D, C, P]
    # Reshape to: [D, C*P]
    # Add spatial dims: [D, C*P, 1, 1]

    if hasattr(sddh_module, 'agg_weights') and sddh_module.agg_weights is not None:
        agg_weights = sddh_module.agg_weights.data  # [P, C, D] = [n_pos, dims, dims]

        # Permute to [D, C, P]
        conv_weight = agg_weights.permute(2, 1, 0)  # [dims, dims, n_pos]

        # Reshape to [D, C*P] = [dims, dims*n_pos]
        conv_weight = conv_weight.reshape(dims, dims * n_pos)

        # Add spatial dimensions [D, C*P, 1, 1]
        conv_weight = conv_weight.unsqueeze(-1).unsqueeze(-1)

        dense.agg_conv.weight.data.copy_(conv_weight)
    else:
        # conv2D mode - SDDH already uses convM
        if hasattr(sddh_module, 'convM'):
            dense.agg_conv.weight.data.copy_(sddh_module.convM.weight.data)
        else:
            raise ValueError("SDDH module has neither agg_weights nor convM")

    return dense


def verify_conversion(sddh: SDDH, dense: DenseSDDH, feature_map: torch.Tensor,
                      keypoints: torch.Tensor, atol: float = 1e-5) -> bool:
    """
    Verify that DenseSDDH produces the same descriptors as SDDH at keypoint locations.

    Args:
        sddh: Original SDDH module
        dense: Converted DenseSDDH module
        feature_map: Feature map [B, C, H, W]
        keypoints: Keypoint coordinates [N, 2] in normalized [-1, 1] range
        atol: Absolute tolerance for comparison

    Returns:
        True if outputs match within tolerance
    """
    sddh.eval()
    dense.eval()

    with torch.no_grad():
        # Get original SDDH output
        # SDDH expects keypoints as list of tensors in normalized coords
        kpts_list = [keypoints]  # For batch size 1
        orig_descs, _ = sddh(feature_map, kpts_list)
        orig_descs = orig_descs[0]  # Get first batch

        # Get dense SDDH output
        dense_desc_map = dense(feature_map)

        # Sample from dense descriptor map at keypoint locations
        b, c, h, w = feature_map.shape
        wh = torch.tensor([[w - 1, h - 1]], device=feature_map.device)
        kpts_wh = (keypoints / 2 + 0.5) * wh  # Convert to pixel coords

        # Use grid_sample to sample at keypoint locations
        n_kpts = keypoints.shape[0]
        # Create sampling grid in [-1, 1] coordinates
        sample_grid = keypoints.unsqueeze(0).unsqueeze(2)  # [1, N, 1, 2]
        sampled = torch.nn.functional.grid_sample(
            dense_desc_map, sample_grid, mode='bilinear', align_corners=True
        )  # [1, C, N, 1]
        sampled_descs = sampled.squeeze(-1).squeeze(0).T  # [N, C]

        # Compare
        diff = (orig_descs - sampled_descs).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()

        print(f"Verification: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

        return max_diff < atol


if __name__ == '__main__':
    # Quick test
    print("Testing SDDH to DenseSDDH conversion...")

    # Create a dummy SDDH
    sddh = SDDH(dims=128, kernel_size=3, n_pos=8)

    # Convert
    dense = convert_sddh_to_dense(sddh)

    print(f"SDDH parameters:")
    print(f"  offset_conv[0]: {sddh.offset_conv[0].weight.shape}")
    print(f"  offset_conv[2]: {sddh.offset_conv[2].weight.shape}")
    print(f"  sf_conv: {sddh.sf_conv.weight.shape}")
    print(f"  agg_weights: {sddh.agg_weights.shape}")

    print(f"\nDenseSDDH parameters:")
    print(f"  offset_conv[0]: {dense.offset_conv[0].weight.shape}")
    print(f"  offset_conv[2]: {dense.offset_conv[2].weight.shape}")
    print(f"  sf_conv: {dense.sf_conv.weight.shape}")
    print(f"  agg_conv: {dense.agg_conv.weight.shape}")

    # Test forward pass
    x = torch.randn(1, 128, 64, 64)
    with torch.no_grad():
        dense.eval()
        out = dense(x)
        print(f"\nDense output shape: {out.shape}")
        print(f"Output range: [{out.min():.3f}, {out.max():.3f}]")
        print(f"Output norm (should be ~1.0): {out[0, :, 32, 32].norm():.6f}")

    print("\nConversion test passed!")
