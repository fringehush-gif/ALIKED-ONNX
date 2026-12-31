#!/usr/bin/env python3
"""
ALIKED Sparse ONNX Export Script

Exports the full ALIKED pipeline (encoder + DKD + SDDH) to a single ONNX model.
The max_keypoints parameter controls how many keypoints to extract.

Usage:
    python export/export_sparse_onnx.py --model aliked-n32 --output models/aliked-n32_sparse.onnx
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # Add export folder

import torch
import torch.nn as nn
import torch.nn.functional as F

# Register DCN ONNX symbolic BEFORE any model import
from deform_conv2 import register_deform_conv2d_onnx_op
register_deform_conv2d_onnx_op(use_gathernd=True)

from nets.aliked import ALIKED, ALIKED_CFGS


def simple_nms(scores: torch.Tensor, nms_radius: int) -> torch.Tensor:
    """Fast Non-maximum suppression using max pooling."""
    zeros = torch.zeros_like(scores)
    max_mask = scores == F.max_pool2d(
        scores, kernel_size=nms_radius * 2 + 1, stride=1, padding=nms_radius
    )

    for _ in range(2):
        supp_mask = F.max_pool2d(
            max_mask.float(), kernel_size=nms_radius * 2 + 1, stride=1, padding=nms_radius
        ) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == F.max_pool2d(
            supp_scores, kernel_size=nms_radius * 2 + 1, stride=1, padding=nms_radius
        )
        max_mask = max_mask | (new_max_mask & (~supp_mask))

    return torch.where(max_mask, scores, zeros)


class ALIKEDSparseONNX(nn.Module):
    """
    ALIKED model for sparse ONNX export.

    Takes image, max_keypoints, and min_score as inputs, outputs keypoints, descriptors, and scores.

    Inputs:
        - image: [1, 3, H, W] - input image (H, W must be divisible by 32)
        - max_keypoints: scalar - maximum number of keypoints to return
        - min_score: scalar - minimum score threshold for keypoint detection

    Outputs:
        - keypoints: [1, max_keypoints, 2] - keypoint coordinates in [-1, 1]
        - descriptors: [1, max_keypoints, 128] - L2-normalized descriptors
        - scores: [1, max_keypoints] - keypoint scores (0 for filtered keypoints)
    """

    def __init__(self, base_model: ALIKED, nms_radius: int = 2,
                 sub_pixel: bool = True, temperature: float = 0.1):
        super().__init__()

        # Copy encoder layers
        self.pool2 = base_model.pool2
        self.pool4 = base_model.pool4
        self.gate = base_model.gate
        self.block1 = base_model.block1
        self.block2 = base_model.block2
        self.block3 = base_model.block3
        self.block4 = base_model.block4

        # Copy feature aggregation layers
        self.conv1 = base_model.conv1
        self.conv2 = base_model.conv2
        self.conv3 = base_model.conv3
        self.conv4 = base_model.conv4
        self.upsample2 = base_model.upsample2
        self.upsample8 = base_model.upsample8
        self.upsample32 = base_model.upsample32

        # Copy score head
        self.score_head = base_model.score_head

        # Copy SDDH
        self.desc_head = base_model.desc_head

        # DKD parameters
        self.nms_radius = nms_radius
        self.sub_pixel = sub_pixel
        self.temperature = temperature
        self.kernel_size = 2 * nms_radius + 1

        # Local grid for soft-argmax
        x = torch.linspace(-nms_radius, nms_radius, self.kernel_size)
        hw_grid = torch.stack(torch.meshgrid([x, x], indexing='ij')).view(2, -1).t()[:, [1, 0]]
        self.register_buffer('hw_grid', hw_grid)

    def encode(self, image: torch.Tensor):
        """Run encoder to get feature map and score map."""
        # Feature encoder
        x1 = self.block1(image)
        x2 = self.pool2(x1)
        x2 = self.block2(x2)
        x3 = self.pool4(x2)
        x3 = self.block3(x3)
        x4 = self.pool4(x3)
        x4 = self.block4(x4)

        # Feature aggregation
        x1 = self.gate(self.conv1(x1))
        x2 = self.gate(self.conv2(x2))
        x3 = self.gate(self.conv3(x3))
        x4 = self.gate(self.conv4(x4))

        x2_up = self.upsample2(x2)
        x3_up = self.upsample8(x3)
        x4_up = self.upsample32(x4)

        x1234 = torch.cat([x1, x2_up, x3_up, x4_up], dim=1)

        # Score map
        score_map = torch.sigmoid(self.score_head(x1234))

        # Broadcast the channel norm without materializing a dense divisor.
        feature_map = x1234 / x1234.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)

        return feature_map, score_map

    def detect_keypoints(self, score_map: torch.Tensor, max_keypoints: torch.Tensor, min_score: torch.Tensor):
        """
        Detect keypoints using NMS and top-k selection.

        Args:
            score_map: [B, 1, H, W] score map
            max_keypoints: scalar, maximum number of keypoints
            min_score: scalar, minimum score threshold

        Returns keypoints in normalized [-1, 1] coordinates.

        This implementation matches the original DKD more closely by:
        1. Applying NMS
        2. Applying score threshold (scores below threshold are zeroed)
        3. Taking top-k from remaining candidates
        """
        b, c, h, w = score_map.shape

        # NMS
        nms_scores = simple_nms(score_map, self.nms_radius)

        # Remove border
        nms_scores = nms_scores.clone()
        nms_scores[:, :, :self.nms_radius, :] = 0
        nms_scores[:, :, :, :self.nms_radius] = 0
        nms_scores[:, :, h - self.nms_radius:, :] = 0
        nms_scores[:, :, :, w - self.nms_radius:] = 0

        # Apply score threshold (like original DKD threshold mode)
        # Zero out scores below threshold so they won't be selected by top-k
        nms_scores = torch.where(nms_scores > min_score, nms_scores, torch.zeros_like(nms_scores))

        # Top-k selection
        # Note: torch.topk requires int k at Python runtime, but ONNX TopK supports dynamic k
        # We use a fixed large k during tracing, then slice based on max_keypoints
        max_possible = (h - 2 * self.nms_radius) * (w - 2 * self.nms_radius)
        trace_k = min(4096, max_possible)  # Fixed k for tracing

        scores_flat = nms_scores.view(b, -1)
        topk_scores, topk_indices = torch.topk(scores_flat, trace_k, dim=1)

        # Dynamically slice to actual max_keypoints (this traces correctly)
        # Ensure max_keypoints is within valid range
        if max_keypoints.dim() == 0:
            k = max_keypoints
        else:
            k = max_keypoints[0]

        # Clamp k to valid range (as tensor operations for proper tracing)
        k = torch.clamp(k, min=1, max=trace_k)

        # Slice to actual k - use narrow/slice which traces correctly
        topk_scores = topk_scores[:, :k.long()]
        topk_indices = topk_indices[:, :k.long()]

        # Convert indices to (x, y) coordinates
        keypoints_x = topk_indices % w
        keypoints_y = topk_indices // w
        keypoints_xy = torch.stack([keypoints_x, keypoints_y], dim=-1).float()  # [B, K, 2]

        if self.sub_pixel:
            # Soft-argmax refinement
            # Same zero-padded windows as Unfold, including zero-score border slots.
            r = self.nms_radius
            padded = F.pad(score_map, (r, r, r, r)).flatten(1)
            stride = w + 2 * r
            delta = self.hw_grid.long() + r  # row-major (x, y) from top left
            start = keypoints_y * stride + keypoints_x
            ids = start.unsqueeze(-1) + (delta[:, 1] * stride + delta[:, 0])
            patch_scores = padded.gather(1, ids.flatten(1)).reshape(b, -1, self.kernel_size ** 2)

            # Soft-argmax
            max_v = patch_scores.max(dim=-1, keepdim=True).values.detach()
            x_exp = ((patch_scores - max_v) / self.temperature).exp()

            # Compute sub-pixel offset
            hw_grid_expanded = self.hw_grid.unsqueeze(0).unsqueeze(0)  # [1, 1, kernel^2, 2]
            x_exp_sum = x_exp.sum(dim=-1, keepdim=True)  # [B, K, 1]
            xy_residual = (x_exp.unsqueeze(-1) * hw_grid_expanded).sum(dim=-2) / x_exp_sum  # [B, K, 2]

            keypoints_xy = keypoints_xy + xy_residual

        # Normalize to [-1, 1]
        # Use tensor operations for dynamic shape support in ONNX
        # Create range tensors that trace to ONNX Range ops
        x_range = torch.arange(w, device=score_map.device, dtype=torch.float32)
        y_range = torch.arange(h, device=score_map.device, dtype=torch.float32)
        # Get max values (w-1 and h-1) as tensors via indexing
        w_max = x_range[-1:].clamp(min=1.0)  # [1] tensor
        h_max = y_range[-1:].clamp(min=1.0)  # [1] tensor
        # Normalize x and y separately
        keypoints_norm_x = keypoints_xy[..., 0:1] / w_max * 2 - 1
        keypoints_norm_y = keypoints_xy[..., 1:2] / h_max * 2 - 1
        keypoints_norm = torch.cat([keypoints_norm_x, keypoints_norm_y], dim=-1)  # [B, K, 2]

        # Get scores at refined positions
        grid = keypoints_norm.unsqueeze(2)  # [B, K, 1, 2]
        kpt_scores = F.grid_sample(score_map, grid, mode='bilinear', align_corners=True)
        kpt_scores = kpt_scores.squeeze(1).squeeze(-1)  # [B, K]

        # Zero out scores for keypoints that didn't pass NMS threshold
        # topk_scores contains the original NMS scores (0 if below threshold)
        passed_threshold = topk_scores > 0
        kpt_scores = torch.where(passed_threshold, kpt_scores, torch.zeros_like(kpt_scores))

        return keypoints_norm, kpt_scores

    def compute_descriptors(self, feature_map: torch.Tensor, keypoints: torch.Tensor):
        """
        Compute SDDH descriptors at keypoint locations.

        Args:
            feature_map: [B, C, H, W] normalized feature map
            keypoints: [B, K, 2] keypoints in [-1, 1] coordinates

        Returns:
            descriptors: [B, K, C] L2-normalized descriptors
        """
        b, c, h, w = feature_map.shape
        k = keypoints.shape[1]

        sddh = self.desc_head
        n_pos = sddh.n_pos
        kernel_size = sddh.kernel_size

        # Create dynamic w_max and h_max tensors for ONNX compatibility
        x_range = torch.arange(w, device=feature_map.device, dtype=torch.float32)
        y_range = torch.arange(h, device=feature_map.device, dtype=torch.float32)
        w_max = x_range[-1:].clamp(min=1.0)  # [1] tensor containing w-1
        h_max = y_range[-1:].clamp(min=1.0)  # [1] tensor containing h-1
        # max_offset uses the larger dimension
        max_offset = torch.maximum(h_max, w_max) / 4.0

        # Convert keypoints to pixel coordinates
        # keypoints are in [-1, 1], convert to [0, w-1] and [0, h-1]
        kpts_x = (keypoints[..., 0:1] / 2 + 0.5) * w_max  # [B, K, 1]
        kpts_y = (keypoints[..., 1:2] / 2 + 0.5) * h_max  # [B, K, 1]
        kpts_wh = torch.cat([kpts_x, kpts_y], dim=-1)  # [B, K, 2]

        # For ONNX export with batch=1, process all keypoints together
        # Extract patches using grid_sample instead of get_patches_lg
        # This is more ONNX-friendly

        all_descriptors = []

        for b_idx in range(b):
            kpts = kpts_wh[b_idx]  # [K, 2]
            feat = feature_map[b_idx]  # [C, H, W]

            # Create patch sampling grid for each keypoint
            # Patch center at kpts, extract kernel_size x kernel_size
            offset_range = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1,
                                       device=feature_map.device, dtype=torch.float32)
            patch_offsets_y, patch_offsets_x = torch.meshgrid(offset_range, offset_range, indexing='ij')
            patch_offsets = torch.stack([patch_offsets_x.flatten(), patch_offsets_y.flatten()], dim=-1)  # [K^2, 2]

            # Sample patches for all keypoints
            # kpts: [K, 2], patch_offsets: [kernel^2, 2]
            # patch_coords: [K, kernel^2, 2]
            kpts_int = kpts.long().float()  # Use integer coords for patch
            patch_coords = kpts_int.unsqueeze(1) + patch_offsets.unsqueeze(0)

            # Normalize to [-1, 1] using dynamic tensors
            patch_coords_norm = patch_coords.clone()
            patch_coords_norm[..., 0] = 2.0 * patch_coords[..., 0] / w_max - 1
            patch_coords_norm[..., 1] = 2.0 * patch_coords[..., 1] / h_max - 1

            # Sample patches: [K, kernel^2, 2] -> [1, K*kernel^2, 1, 2]
            grid = patch_coords_norm.reshape(1, k * kernel_size * kernel_size, 1, 2)
            patches_flat = F.grid_sample(feat.unsqueeze(0), grid, mode='bilinear', align_corners=True)
            patches = patches_flat.reshape(c, k, kernel_size, kernel_size).permute(1, 0, 2, 3)  # [K, C, ks, ks]

            # Compute offsets from patches
            offsets = sddh.offset_conv(patches).clamp(-max_offset, max_offset)  # [K, 2*n_pos, 1, 1]
            offsets = offsets.squeeze(-1).squeeze(-1)  # [K, 2*n_pos]
            offsets = offsets.view(k, 2, n_pos).permute(0, 2, 1)  # [K, n_pos, 2]

            # Sample features at offset positions
            # Sample positions = kpts_wh + offsets
            sample_pos = kpts.unsqueeze(1) + offsets  # [K, n_pos, 2]
            sample_pos_norm = sample_pos.clone()
            sample_pos_norm[..., 0] = 2.0 * sample_pos[..., 0] / w_max - 1
            sample_pos_norm[..., 1] = 2.0 * sample_pos[..., 1] / h_max - 1

            # Sample: [K, n_pos, 2] -> [1, K*n_pos, 1, 2]
            sample_grid = sample_pos_norm.reshape(1, k * n_pos, 1, 2)
            sampled_features = F.grid_sample(feat.unsqueeze(0), sample_grid, mode='bilinear', align_corners=True)
            sampled_features = sampled_features.reshape(c, k, n_pos).permute(1, 0, 2)  # [K, C, n_pos]

            # Apply sf_conv (1x1 conv)
            sf_input = sampled_features.unsqueeze(-1)  # [K, C, n_pos, 1]
            # Reshape for conv: [K*n_pos, C, 1, 1]
            sf_input = sf_input.permute(0, 2, 1, 3).reshape(k * n_pos, c, 1, 1)
            sf_output = torch.selu_(sddh.sf_conv(sf_input))
            sf_output = sf_output.reshape(k, n_pos, c).permute(0, 2, 1)  # [K, C, n_pos]

            # Aggregate with einsum (matching original SDDH)
            if hasattr(sddh, 'agg_weights') and sddh.agg_weights is not None:
                descs = torch.einsum('kcp,pcd->kd', sf_output, sddh.agg_weights)
            else:
                # conv2D mode
                sf_flat = sf_output.reshape(k, c * n_pos, 1, 1)
                descs = sddh.convM(sf_flat).squeeze(-1).squeeze(-1)

            # Normalize
            descs = F.normalize(descs, p=2, dim=1)  # [K, C]
            all_descriptors.append(descs)

        descriptors = torch.stack(all_descriptors, dim=0)  # [B, K, C]
        return descriptors

    def forward(self, image: torch.Tensor, max_keypoints: torch.Tensor, min_score: torch.Tensor):
        """
        Full ALIKED pipeline.

        Args:
            image: [1, 3, H, W] input image
            max_keypoints: scalar, maximum number of keypoints
            min_score: scalar, minimum score threshold for keypoint detection

        Returns:
            keypoints: [1, K, 2] in [-1, 1] coordinates
            descriptors: [1, K, 128]
            scores: [1, K]
        """
        # Encode
        feature_map, score_map = self.encode(image)

        # Detect keypoints
        keypoints, scores = self.detect_keypoints(score_map, max_keypoints, min_score)

        # Compute descriptors
        descriptors = self.compute_descriptors(feature_map, keypoints)

        return keypoints, descriptors, scores


def export_aliked_sparse_onnx(
    model_name: str = 'aliked-n32',
    output_path: str = None,
    opset_version: int = 17,
    device: str = 'cpu',
    input_height: int = 480,
    input_width: int = 640,
    default_max_keypoints: int = 1000,
    default_min_score: float = 0.2,
):
    """
    Export ALIKED with sparse keypoint detection to ONNX.

    The exported model has three inputs:
        - image: [1, 3, H, W] input image
        - max_keypoints: scalar int64, maximum keypoints to return
        - min_score: scalar float32, minimum score threshold

    Both max_keypoints and min_score can be specified at runtime.
    """
    if output_path is None:
        output_path = f'models/{model_name}_sparse.onnx'

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    print(f"Loading {model_name}...")
    base_model = ALIKED(
        model_name=model_name,
        device=device,
        top_k=-1,
        scores_th=default_min_score,
        n_limit=5000,
        load_pretrained=True
    )
    base_model.eval()

    # Create export wrapper
    export_model = ALIKEDSparseONNX(base_model)
    export_model.to(device)
    export_model.eval()

    # Create dummy inputs
    assert input_height % 32 == 0, f"input_height must be divisible by 32"
    assert input_width % 32 == 0, f"input_width must be divisible by 32"

    dummy_image = torch.randn(1, 3, input_height, input_width, device=device)
    dummy_max_keypoints = torch.tensor(default_max_keypoints, dtype=torch.int64, device=device)
    dummy_min_score = torch.tensor(default_min_score, dtype=torch.float32, device=device)

    # Dynamic axes
    dynamic_axes = {
        'image': {2: 'height', 3: 'width'},
        'keypoints': {1: 'num_keypoints'},
        'descriptors': {1: 'num_keypoints'},
        'scores': {1: 'num_keypoints'},
    }

    print(f"Exporting to {output_path}...")
    print(f"  Opset version: {opset_version}")
    print(f"  Example input shape: {dummy_image.shape}")
    print(f"  Default max_keypoints: {default_max_keypoints}")
    print(f"  Default min_score: {default_min_score}")

    # Test forward pass first
    with torch.no_grad():
        kpts, descs, scores = export_model(dummy_image, dummy_max_keypoints, dummy_min_score)
        print(f"  Test output: keypoints={kpts.shape}, descriptors={descs.shape}, scores={scores.shape}")

    # Export to ONNX using legacy exporter (required for custom DCN symbolic)
    torch.onnx.export(
        export_model,
        (dummy_image, dummy_max_keypoints, dummy_min_score),
        output_path,
        opset_version=opset_version,
        input_names=['image', 'max_keypoints', 'min_score'],
        output_names=['keypoints', 'descriptors', 'scores'],
        dynamic_axes=dynamic_axes,
        do_constant_folding=False,  # Must be False to preserve dynamic Shape operations for DCN
        verbose=False,
        dynamo=False,  # Use legacy TorchScript exporter for custom DCN symbolic
    )

    print(f"Export successful: {output_path}")
    return output_path


def validate_sparse_onnx(onnx_path: str, model_name: str = 'aliked-n32', device: str = 'cpu'):
    """Validate the sparse ONNX model matches PyTorch output."""
    try:
        import onnxruntime as ort
        import onnx
        import numpy as np
    except ImportError:
        print("onnxruntime not installed, skipping validation")
        return True

    print(f"\nValidating ONNX vs PyTorch...")

    # Check what inputs the ONNX model expects
    model = onnx.load(onnx_path)
    input_names = [inp.name for inp in model.graph.input]
    print(f"  ONNX inputs: {input_names}")

    # Load PyTorch model
    base_model = ALIKED(model_name=model_name, device=device, load_pretrained=True)
    base_model.eval()
    export_model = ALIKEDSparseONNX(base_model)
    export_model.to(device)
    export_model.eval()

    # Load ONNX model
    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    # Test input
    test_image = torch.rand(1, 3, 480, 640, device=device)
    max_keypoints = torch.tensor(1000, dtype=torch.int64, device=device)
    min_score = torch.tensor(0.2, dtype=torch.float32, device=device)

    # PyTorch forward
    with torch.no_grad():
        pt_kpts, pt_descs, pt_scores = export_model(test_image, max_keypoints, min_score)

    # ONNX forward - provide all inputs that the model expects
    onnx_inputs = {'image': test_image.cpu().numpy()}
    if 'max_keypoints' in input_names:
        onnx_inputs['max_keypoints'] = max_keypoints.cpu().numpy()
    if 'min_score' in input_names:
        onnx_inputs['min_score'] = min_score.cpu().numpy()

    onnx_outputs = ort_session.run(None, onnx_inputs)
    onnx_kpts = torch.from_numpy(onnx_outputs[0])
    onnx_descs = torch.from_numpy(onnx_outputs[1])
    onnx_scores = torch.from_numpy(onnx_outputs[2])

    # Compare
    kpts_diff = torch.abs(pt_kpts.cpu() - onnx_kpts).max().item()
    descs_diff = torch.abs(pt_descs.cpu() - onnx_descs).max().item()
    scores_diff = torch.abs(pt_scores.cpu() - onnx_scores).max().item()

    print(f"  Keypoints max diff: {kpts_diff:.6e}")
    print(f"  Descriptors max diff: {descs_diff:.6e}")
    print(f"  Scores max diff: {scores_diff:.6e}")

    passed = kpts_diff < 1e-4 and descs_diff < 1e-4 and scores_diff < 1e-4
    print(f"  {'PASSED' if passed else 'FAILED'}")

    return passed


def validate_vs_original(model_name: str = 'aliked-n32', device: str = 'cpu'):
    """Validate sparse ONNX model outputs match original ALIKED."""
    print(f"\nValidating sparse model vs original ALIKED...")

    # Load both models
    original_model = ALIKED(
        model_name=model_name,
        device=device,
        top_k=500,
        scores_th=0.0,
        n_limit=5000,
        load_pretrained=True
    )
    original_model.eval()

    sparse_model = ALIKEDSparseONNX(original_model)
    sparse_model.to(device)
    sparse_model.eval()

    # Test image
    test_image = torch.rand(1, 3, 480, 640, device=device)
    max_keypoints = torch.tensor(500, dtype=torch.int64, device=device)
    min_score = torch.tensor(0.0, dtype=torch.float32, device=device)  # Use same threshold

    with torch.no_grad():
        # Original model - use extract_dense_map + dkd to avoid cuda.synchronize
        feature_map, score_map = original_model.extract_dense_map(test_image)
        keypoints, kptscores, _ = original_model.dkd(score_map)
        orig_descs_list, _ = original_model.desc_head(feature_map, keypoints)

        orig_kpts = keypoints[0]  # [N, 2]
        orig_descs = orig_descs_list[0]  # [N, C]
        orig_scores = kptscores[0]  # [N]

        # Sparse model
        sparse_kpts, sparse_descs, sparse_scores = sparse_model(test_image, max_keypoints, min_score)
        sparse_kpts = sparse_kpts[0]  # [K, 2]
        sparse_descs = sparse_descs[0]  # [K, C]
        sparse_scores = sparse_scores[0]  # [K]

    print(f"  Original: {orig_kpts.shape[0]} keypoints")
    print(f"  Sparse: {sparse_kpts.shape[0]} keypoints")

    # Match keypoints and compare descriptors
    # Find matching keypoints (within small distance)
    n_orig = orig_kpts.shape[0]
    n_sparse = sparse_kpts.shape[0]
    n_match = min(n_orig, n_sparse)

    # Compare top keypoints by score (should be similar)
    orig_order = orig_scores.argsort(descending=True)
    sparse_order = sparse_scores.argsort(descending=True)

    # Check if top keypoints are at similar locations
    matches = 0
    descriptor_sims = []

    for i in range(min(100, n_match)):
        orig_kpt = orig_kpts[orig_order[i]]

        # Find closest sparse keypoint
        dists = ((sparse_kpts - orig_kpt.unsqueeze(0)) ** 2).sum(dim=1).sqrt()
        min_idx = dists.argmin()
        min_dist = dists[min_idx]

        if min_dist < 0.02:  # Close enough (in normalized coords)
            matches += 1
            # Compare descriptors
            sim = (orig_descs[orig_order[i]] * sparse_descs[min_idx]).sum().item()
            descriptor_sims.append(sim)

    print(f"  Matched keypoints (top 100): {matches}")
    if descriptor_sims:
        mean_sim = sum(descriptor_sims) / len(descriptor_sims)
        print(f"  Descriptor similarity (matched): mean={mean_sim:.4f}")
        return mean_sim > 0.95

    return matches > 50


def main():
    parser = argparse.ArgumentParser(description='Export ALIKED sparse to ONNX')
    parser.add_argument('--model', type=str, default='aliked-n32',
                        choices=list(ALIKED_CFGS.keys()),
                        help='Model variant to export')
    parser.add_argument('--output', type=str, default=None,
                        help='Output ONNX file path')
    parser.add_argument('--opset', type=int, default=17,
                        help='ONNX opset version')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use for export')
    parser.add_argument('--height', type=int, default=480,
                        help='Example input height (divisible by 32)')
    parser.add_argument('--width', type=int, default=640,
                        help='Example input width (divisible by 32)')
    parser.add_argument('--max-keypoints', type=int, default=1000,
                        help='Default max keypoints for export')
    parser.add_argument('--min-score', type=float, default=0.2,
                        help='Default minimum score threshold for keypoint detection')
    parser.add_argument('--validate', action='store_true',
                        help='Validate the exported model')

    args = parser.parse_args()

    onnx_path = export_aliked_sparse_onnx(
        model_name=args.model,
        output_path=args.output,
        opset_version=args.opset,
        device=args.device,
        input_height=args.height,
        input_width=args.width,
        default_max_keypoints=args.max_keypoints,
        default_min_score=args.min_score,
    )

    if args.validate:
        validate_vs_original(model_name=args.model, device=args.device)
        validate_sparse_onnx(onnx_path, model_name=args.model, device=args.device)


if __name__ == '__main__':
    main()
