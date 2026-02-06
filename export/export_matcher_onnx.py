#!/usr/bin/env python3
"""
ONNX Export Script for Brute-Force Feature Matcher

Exports the BruteForceMatcherONNX model to ONNX format with dynamic input and output axes.
The output size varies dynamically based on the number of valid matches.

Usage:
    python export/export_matcher_onnx.py --output models/brute_force_matcher.onnx
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from export.brute_force_matcher import BruteForceMatcherONNX


def export_matcher_onnx(
    output_path: str = 'models/brute_force_matcher.onnx',
    opset_version: int = 17,
    example_n1: int = 256,
    example_n2: int = 256,
    example_dim: int = 128,
):
    """
    Export BruteForceMatcherONNX to ONNX format with dynamic output shapes.

    Args:
        output_path: Path to save ONNX model
        opset_version: ONNX opset version
        example_n1: Example number of descriptors in first set
        example_n2: Example number of descriptors in second set
        example_dim: Example descriptor dimension

    Returns:
        Path to exported ONNX model
    """
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    print("Creating BruteForceMatcherONNX...")
    model = BruteForceMatcherONNX()
    model.eval()

    # Create example inputs (L2-normalized)
    # Make some descriptors similar to ensure matches during tracing
    torch.manual_seed(42)
    descs1 = torch.randn(example_n1, example_dim)
    descs1 = descs1 / descs1.norm(dim=1, keepdim=True)
    descs2 = torch.randn(example_n2, example_dim)
    # Make first descriptors similar for tracing
    n_similar = min(20, example_n1, example_n2)
    descs2[:n_similar] = descs1[:n_similar] + 0.05 * torch.randn(n_similar, example_dim)
    descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

    # Use NO filtering during tracing to ensure all paths are captured
    # The model will correctly apply filters at runtime
    min_cossim = torch.tensor(0.0, dtype=torch.float32)
    max_ratio = torch.tensor(0.0, dtype=torch.float32)
    cross_check = torch.tensor(0, dtype=torch.int64)

    # Dynamic axes for both inputs and outputs
    dynamic_axes = {
        'descs1': {0: 'num_descs1', 1: 'desc_dim'},
        'descs2': {0: 'num_descs2', 1: 'desc_dim'},
        'idx0': {0: 'num_matches'},
        'idx1': {0: 'num_matches'},
        'scores': {0: 'num_matches'},
    }

    print(f"Exporting to {output_path}...")
    print(f"  Opset version: {opset_version}")
    print(f"  Example input shapes: descs1={descs1.shape}, descs2={descs2.shape}")

    # Export to ONNX using legacy exporter
    torch.onnx.export(
        model,
        (descs1, descs2, min_cossim, max_ratio, cross_check),
        output_path,
        opset_version=opset_version,
        input_names=['descs1', 'descs2', 'min_cossim', 'max_ratio', 'cross_check'],
        output_names=['idx0', 'idx1', 'scores'],
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
        verbose=False,
        dynamo=False,  # Use legacy TorchScript exporter
    )

    print(f"Export successful: {output_path}")

    # Print model info
    print("\nModel inputs:")
    print("  descs1: float32 [N1, D] (dynamic)")
    print("  descs2: float32 [N2, D] (dynamic)")
    print("  min_cossim: float32 scalar (0 = disabled)")
    print("  max_ratio: float32 scalar (0 = disabled)")
    print("  cross_check: int64 scalar (0 or 1)")

    print("\nModel outputs:")
    print("  idx0: int64 [M] (dynamic, M = number of matches)")
    print("  idx1: int64 [M]")
    print("  scores: float32 [M]")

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
        print(f"\n  Inputs:")
        for inp in model.graph.input:
            dims = [d.dim_value if d.dim_value else d.dim_param for d in inp.type.tensor_type.shape.dim]
            print(f"    - {inp.name}: {dims}")

        print(f"\n  Outputs:")
        for out in model.graph.output:
            dims = [d.dim_value if d.dim_value else d.dim_param for d in out.type.tensor_type.shape.dim]
            print(f"    - {out.name}: {dims}")

        return True
    except ImportError:
        print("  onnx package not installed, skipping verification")
        return True
    except Exception as e:
        print(f"  ONNX verification failed: {e}")
        return False


def test_onnx_model(onnx_path: str):
    """Quick test of the exported model."""
    try:
        import onnxruntime as ort
        import numpy as np

        print(f"\nTesting ONNX model: {onnx_path}")
        sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

        # Create test inputs
        torch.manual_seed(123)
        descs1 = torch.randn(50, 128)
        descs1 = descs1 / descs1.norm(dim=1, keepdim=True)
        descs2 = torch.randn(40, 128)
        descs2[:10] = descs1[:10] + 0.1 * torch.randn(10, 128)
        descs2 = descs2 / descs2.norm(dim=1, keepdim=True)

        # Test with different filter settings
        test_cases = [
            (0.0, 0.0, 0, "No filtering"),
            (0.5, 0.0, 0, "Cosine threshold"),
            (0.0, 0.8, 0, "Ratio test"),
            (0.0, 0.0, 1, "Cross-check"),
            (0.5, 0.8, 1, "All filters"),
        ]

        print("  Testing filter combinations:")
        for cossim, ratio, cc, desc in test_cases:
            outputs = sess.run(None, {
                'descs1': descs1.numpy(),
                'descs2': descs2.numpy(),
                'min_cossim': np.array(cossim, dtype=np.float32),
                'max_ratio': np.array(ratio, dtype=np.float32),
                'cross_check': np.array(cc, dtype=np.int64),
            })
            print(f"    {desc}: {len(outputs[0])} matches")

        return True
    except Exception as e:
        print(f"  Test failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Export Brute-Force Matcher to ONNX')
    parser.add_argument('--output', type=str, default='models/brute_force_matcher.onnx',
                        help='Output ONNX file path')
    parser.add_argument('--opset', type=int, default=17,
                        help='ONNX opset version')
    parser.add_argument('--verify', action='store_true',
                        help='Verify the exported model')
    parser.add_argument('--test', action='store_true',
                        help='Run quick test of the exported model')

    args = parser.parse_args()

    onnx_path = export_matcher_onnx(
        output_path=args.output,
        opset_version=args.opset,
    )

    if args.verify:
        verify_onnx_model(onnx_path)

    if args.test:
        test_onnx_model(onnx_path)


if __name__ == '__main__':
    main()
