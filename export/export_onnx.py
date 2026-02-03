#!/usr/bin/env python3
"""
ALIKED ONNX Export Script

Exports the dense feature extraction part of ALIKED (encoder + score_head) to ONNX format.
Post-processing (NMS, soft-argmax, descriptor sampling) is handled in C++.

Usage:
    python export/export_onnx.py --model aliked-n32 --output models/aliked-n32.onnx
"""

import argparse
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # Add export folder

import torch
import torch.nn as nn
from torchvision.models import resnet

# Register DCN ONNX symbolic BEFORE any model import
from deform_conv2 import register_deform_conv2d_onnx_op
register_deform_conv2d_onnx_op(use_gathernd=True)

from nets.aliked import ALIKED, ALIKED_CFGS
from nets.blocks import ConvBlock, ResBlock, SDDH
from export.convert_sddh_weights import convert_sddh_to_dense


class ALIKEDDenseONNX(nn.Module):
    """
    Wrapper that exports the dense feature extraction and descriptor computation of ALIKED.

    Input: Pre-padded image tensor (B, 3, H, W) where H, W are divisible by 32
    Output:
        - descriptor_map (B, dim, H, W): Dense descriptor map (with SDDH applied)
        - score_map (B, 1, H, W): Sigmoid score map
    """

    def __init__(self, base_model: ALIKED):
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

        # Convert SDDH to dense version for ONNX export
        self.dense_sddh = convert_sddh_to_dense(base_model.desc_head)

    def forward(self, image: torch.Tensor):
        """
        Forward pass for dense feature extraction and descriptor computation.

        Args:
            image: Pre-padded image tensor (B, 3, H, W), H and W divisible by 32
                   Values should be in [0, 1] range

        Returns:
            descriptor_map: Dense descriptor map (B, dim, H, W), normalized
            score_map: Score map after sigmoid (B, 1, H, W)
        """
        # Feature encoder
        x1 = self.block1(image)  # B x c1 x H x W
        x2 = self.pool2(x1)
        x2 = self.block2(x2)  # B x c2 x H/2 x W/2
        x3 = self.pool4(x2)
        x3 = self.block3(x3)  # B x c3 x H/8 x W/8
        x4 = self.pool4(x3)
        x4 = self.block4(x4)  # B x dim x H/32 x W/32

        # Feature aggregation
        x1 = self.gate(self.conv1(x1))  # B x dim//4 x H x W
        x2 = self.gate(self.conv2(x2))  # B x dim//4 x H//2 x W//2
        x3 = self.gate(self.conv3(x3))  # B x dim//4 x H//8 x W//8
        x4 = self.gate(self.conv4(x4))  # B x dim//4 x H//32 x W//32

        x2_up = self.upsample2(x2)   # B x dim//4 x H x W
        x3_up = self.upsample8(x3)   # B x dim//4 x H x W
        x4_up = self.upsample32(x4)  # B x dim//4 x H x W

        x1234 = torch.cat([x1, x2_up, x3_up, x4_up], dim=1)  # B x dim x H x W

        # Score head
        score_map = torch.sigmoid(self.score_head(x1234))  # B x 1 x H x W

        # Normalize features (SDDH expects normalized input)
        feature_map = torch.nn.functional.normalize(x1234, p=2, dim=1)  # B x dim x H x W

        # Dense descriptors using SDDH (on normalized features)
        descriptor_map = self.dense_sddh(feature_map)  # B x dim x H x W

        return descriptor_map, score_map


def export_aliked_onnx(
    model_name: str = 'aliked-n32',
    output_path: str = None,
    opset_version: int = 17,
    device: str = 'cpu',
    input_height: int = 480,
    input_width: int = 640,
):
    """
    Export ALIKED with dense descriptors to ONNX.

    The exported model outputs:
    - descriptor_map: Dense descriptor map with SDDH applied (B, dim, H, W)
    - score_map: Keypoint score map (B, 1, H, W)

    The C++ code can simply sample from descriptor_map at keypoint locations
    to get descriptors that match Python output.

    Args:
        model_name: Name of the ALIKED model variant
        output_path: Output ONNX file path
        opset_version: ONNX opset version (must be >= 12 for DCN)
        device: Device to use for export
        input_height: Example input height (must be divisible by 32)
        input_width: Example input width (must be divisible by 32)

    Returns:
        Path to the exported ONNX file
    """
    if output_path is None:
        output_path = f'models/{model_name}.onnx'

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    print(f"Loading {model_name}...")
    base_model = ALIKED(
        model_name=model_name,
        device=device,
        top_k=-1,
        scores_th=0.2,
        n_limit=5000,
        load_pretrained=True
    )
    base_model.eval()

    # Create export wrapper
    export_model = ALIKEDDenseONNX(base_model)
    export_model.to(device)
    export_model.eval()

    # Create dummy input (must be divisible by 32)
    assert input_height % 32 == 0, f"input_height must be divisible by 32, got {input_height}"
    assert input_width % 32 == 0, f"input_width must be divisible by 32, got {input_width}"

    dummy_input = torch.randn(1, 3, input_height, input_width, device=device)

    # Dynamic axes for variable input sizes
    dynamic_axes = {
        'image': {0: 'batch', 2: 'height', 3: 'width'},
        'descriptor_map': {0: 'batch', 2: 'height', 3: 'width'},
        'score_map': {0: 'batch', 2: 'height', 3: 'width'}
    }

    print(f"Exporting to {output_path}...")
    print(f"  Opset version: {opset_version}")
    print(f"  Example input shape: {dummy_input.shape}")

    # Export to ONNX using legacy exporter (required for custom DCN symbolic)
    # The dynamo exporter doesn't support custom op symbolics registered via register_custom_op_symbolic
    torch.onnx.export(
        export_model,
        dummy_input,
        output_path,
        opset_version=opset_version,
        input_names=['image'],
        output_names=['descriptor_map', 'score_map'],
        dynamic_axes=dynamic_axes,
        do_constant_folding=False,  # Must be False to preserve dynamic Shape operations for DCN
        verbose=False,
        dynamo=False,  # Use legacy TorchScript exporter for custom DCN symbolic
    )

    print(f"Export successful: {output_path}")
    print(f"  Output 'descriptor_map' now includes SDDH - sample at keypoint locations for descriptors")

    return output_path


def verify_onnx_model(onnx_path: str):
    """Verify the exported ONNX model can be loaded and checked."""
    try:
        import onnx
        print(f"\nVerifying ONNX model: {onnx_path}")
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        print("  ONNX model is valid!")

        # Print model info
        print(f"  Inputs:")
        for input in model.graph.input:
            print(f"    - {input.name}: {[d.dim_value or d.dim_param for d in input.type.tensor_type.shape.dim]}")
        print(f"  Outputs:")
        for output in model.graph.output:
            print(f"    - {output.name}: {[d.dim_value or d.dim_param for d in output.type.tensor_type.shape.dim]}")

        return True
    except ImportError:
        print("  onnx package not installed, skipping verification")
        return True
    except Exception as e:
        print(f"  ONNX verification failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Export ALIKED to ONNX')
    parser.add_argument('--model', type=str, default='aliked-n32',
                        choices=list(ALIKED_CFGS.keys()),
                        help='Model variant to export')
    parser.add_argument('--output', type=str, default=None,
                        help='Output ONNX file path')
    parser.add_argument('--opset', type=int, default=17,
                        help='ONNX opset version (minimum 12 for DCN)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use for export')
    parser.add_argument('--height', type=int, default=480,
                        help='Example input height (divisible by 32)')
    parser.add_argument('--width', type=int, default=640,
                        help='Example input width (divisible by 32)')
    parser.add_argument('--verify', action='store_true',
                        help='Verify the exported model')

    args = parser.parse_args()

    if args.opset < 12:
        print("Warning: opset version < 12 may not support deformable convolutions")
        args.opset = 12

    onnx_path = export_aliked_onnx(
        model_name=args.model,
        output_path=args.output,
        opset_version=args.opset,
        device=args.device,
        input_height=args.height,
        input_width=args.width,
    )

    if args.verify:
        verify_onnx_model(onnx_path)


if __name__ == '__main__':
    main()
