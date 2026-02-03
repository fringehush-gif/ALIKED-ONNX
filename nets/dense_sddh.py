"""
Dense SDDH - Computes descriptors at every pixel location.

This module replaces the sparse SDDH computation (per-keypoint) with a dense
computation that produces descriptors at every pixel. The C++ code then simply
samples from this dense descriptor map at keypoint locations.

The key differences from the original SDDH:
1. offset_conv uses padding=1 to produce dense output (same spatial size)
2. grid_sample is applied densely for each offset position
3. Aggregation uses 1x1 conv instead of einsum (equivalent but ONNX-friendly)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseSDDH(nn.Module):
    """
    Dense SDDH that computes descriptors at every pixel.
    Output can be sampled at keypoint locations using bilinear interpolation.

    Args:
        dims: Feature dimension (default: 128)
        n_pos: Number of offset positions to sample (default: 8)
        kernel_size: Kernel size for offset prediction (default: 3)
    """

    def __init__(self, dims: int = 128, n_pos: int = 8, kernel_size: int = 3,
                 gate: nn.Module = None):
        super().__init__()
        self.dims = dims
        self.n_pos = n_pos
        self.kernel_size = kernel_size

        # Default gate is SELU (matching ALIKED's default)
        if gate is None:
            gate = nn.SELU(inplace=True)

        # Offset prediction - padding to maintain spatial size
        # First conv: dims -> 2*n_pos with gate activation
        # Second conv: 2*n_pos -> 2*n_pos (1x1)
        self.offset_conv = nn.Sequential(
            nn.Conv2d(dims, 2 * n_pos, kernel_size=kernel_size, padding=kernel_size // 2),
            gate,
            nn.Conv2d(2 * n_pos, 2 * n_pos, kernel_size=1),
        )

        # Feature transform (same as original SDDH)
        self.sf_conv = nn.Conv2d(dims, dims, kernel_size=1, bias=False)

        # Aggregation via 1x1 conv (replaces einsum)
        # This is equivalent to: einsum('ncp,pcd->nd', features, agg_weights)
        # Input: [B, C*n_pos, H, W], Output: [B, C, H, W]
        self.agg_conv = nn.Conv2d(dims * n_pos, dims, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute dense descriptors.

        Args:
            x: Feature map [B, C, H, W]

        Returns:
            Dense descriptor map [B, C, H, W], normalized
        """
        b, c, h, w = x.shape

        # 1. Predict offsets at every pixel
        offsets = self.offset_conv(x)  # [B, 2*n_pos, H, W]

        # Clamp offsets to reasonable range
        max_offset = max(h, w) / 4.0
        offsets = offsets.clamp(-max_offset, max_offset)

        # Reshape to [B, n_pos, 2, H, W]
        # SDDH uses view(N, 2, n_pos).permute(0, 2, 1) which means:
        # Conv output channels are [x0, x1, ..., x7, y0, y1, ..., y7]
        # So we need to match this: view as [B, 2, n_pos, H, W] then permute to [B, n_pos, 2, H, W]
        offsets = offsets.view(b, 2, self.n_pos, h, w).permute(0, 2, 1, 3, 4)  # [B, n_pos, 2, H, W]

        # 2. Create base grid [H, W, 2] with (x, y) coordinates
        grid_y, grid_x = torch.meshgrid(
            torch.arange(h, device=x.device, dtype=x.dtype),
            torch.arange(w, device=x.device, dtype=x.dtype),
            indexing='ij'
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1)  # [H, W, 2]

        # 3. Sample features at each offset position
        sampled = []
        for p in range(self.n_pos):
            # Get offsets for this position: [B, 2, H, W] -> [B, H, W, 2]
            offset_p = offsets[:, p].permute(0, 2, 3, 1)  # [B, H, W, 2]

            # Add offsets to base grid
            sample_grid = base_grid.unsqueeze(0) + offset_p  # [B, H, W, 2]

            # Normalize to [-1, 1] for grid_sample
            sample_grid_norm = sample_grid.clone()
            sample_grid_norm[..., 0] = 2.0 * sample_grid[..., 0] / (w - 1) - 1
            sample_grid_norm[..., 1] = 2.0 * sample_grid[..., 1] / (h - 1) - 1

            # Sample features at offset positions
            feat_p = F.grid_sample(x, sample_grid_norm, mode='bilinear',
                                   align_corners=True, padding_mode='border')
            sampled.append(feat_p)

        # 4. Stack sampled features: [B, C, n_pos, H, W]
        features = torch.stack(sampled, dim=2)

        # 5. Apply sf_conv with SELU activation
        # Need to reshape to [B*n_pos, C, H, W] for sf_conv
        # First permute to [B, n_pos, C, H, W], then reshape
        features = features.permute(0, 2, 1, 3, 4)  # [B, n_pos, C, H, W]
        features = features.reshape(b * self.n_pos, c, h, w)  # [B*n_pos, C, H, W]
        features = torch.selu_(self.sf_conv(features))
        features = features.reshape(b, self.n_pos, c, h, w)  # [B, n_pos, C, H, W]

        # 6. Aggregate with 1x1 conv
        # Rearrange to [B, C, n_pos, H, W] -> [B, C*n_pos, H, W]
        features = features.permute(0, 2, 1, 3, 4)  # [B, C, n_pos, H, W]
        features = features.reshape(b, c * self.n_pos, h, w)  # [B, C*n_pos, H, W]
        descs = self.agg_conv(features)  # [B, C, H, W]

        # 7. Normalize descriptors
        descs = F.normalize(descs, p=2, dim=1)

        return descs
