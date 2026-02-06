# ALIKED ONNX Export

This module provides tools for exporting ALIKED models to ONNX format for deployment in C++ or other ONNX-compatible runtimes.

## Export Modes

ALIKED can be exported in two modes, each with different trade-offs:

| Mode | Description | Post-processing | Descriptor Quality |
|------|-------------|-----------------|-------------------|
| **Sparse** | Full pipeline (encoder + DKD + SDDH) | Minimal (filtering only) | Exact match (100%) |
| **Dense** | Encoder only (feature map + score map) | Full NMS + soft-argmax + sampling | Approximate (~15% similarity) |

### Sparse Mode (Recommended)

Exports the complete ALIKED pipeline including keypoint detection (DKD) and descriptor computation (SDDH) inside the ONNX model.

**Advantages:**
- Descriptors match the original PyTorch model exactly
- Minimal C++ post-processing required (just filtering by score/bounds)
- Single model file contains everything
- Both `max_keypoints` and `min_score` can be configured at runtime

**Disadvantages:**
- Slightly larger model size
- Less flexibility for custom post-processing

**Usage:**
```bash
python export/export_sparse_onnx.py \
    --model aliked-n32 \
    --output models/aliked-n32_sparse.onnx \
    --max-keypoints 1000 \
    --min-score 0.2
```

**Inputs:**
- `image`: [1, 3, H, W] - Input image (RGB, normalized to [0, 1])
- `max_keypoints`: scalar int64 - Maximum number of keypoints to return
- `min_score`: scalar float32 - Minimum score threshold for keypoint detection

**Outputs:**
- `keypoints`: [1, K, 2] - Keypoint coordinates in normalized [-1, 1] range
- `descriptors`: [1, K, 128] - L2-normalized descriptors
- `scores`: [1, K] - Keypoint scores (0 for below-threshold keypoints)

### Dense Mode

Exports only the encoder, producing dense feature and score maps. Post-processing (NMS, soft-argmax, descriptor sampling) is done in C++.

**Advantages:**
- Smaller model size
- Full control over post-processing parameters at runtime
- Can adjust score threshold without re-exporting

**Disadvantages:**
- Descriptors use simple bilinear sampling instead of SDDH
- Lower descriptor quality (~15% cosine similarity vs original)
- More complex C++ implementation required

**Usage:**
```bash
python export/export_onnx.py \
    --model aliked-n32 \
    --output models/aliked-n32_dense.onnx
```

**Outputs:**
- `descriptor_map`: [1, 128, H, W] - Dense descriptor map (with SDDH applied)
- `score_map`: [1, 1, H, W] - Score map for keypoint detection

## Supported Models

| Model | Description | Descriptor Dim |
|-------|-------------|----------------|
| `aliked-n16` | Lightweight, 16 sample positions | 128 |
| `aliked-n16rot` | With rotation augmentation | 128 |
| `aliked-n32` | Standard, 32 sample positions | 128 |
| `aliked-n32rot` | With rotation augmentation | 128 |

## Dynamic Resolution Support

Both export modes support dynamic input resolutions. The ONNX model accepts any image size that is divisible by 32.

```python
# Export with example resolution (doesn't limit runtime resolution)
python export/export_sparse_onnx.py --height 480 --width 640 ...
```

At runtime, the model works with any resolution:
- 480x640, 720x1280, 1080x1920, etc.
- Non-divisible dimensions are automatically padded

## Export Options

### Sparse Export (`export_sparse_onnx.py`)

| Option | Default | Description |
|--------|---------|-------------|
| `--model` | `aliked-n32` | Model variant to export |
| `--output` | `models/<model>_sparse.onnx` | Output path |
| `--max-keypoints` | 1000 | Default maximum keypoints to detect |
| `--min-score` | 0.2 | Default minimum score threshold |
| `--height` | 480 | Example input height |
| `--width` | 640 | Example input width |
| `--opset` | 17 | ONNX opset version |

### Dense Export (`export_onnx.py`)

| Option | Default | Description |
|--------|---------|-------------|
| `--model` | `aliked-n32` | Model variant to export |
| `--output` | `models/<model>.onnx` | Output path |
| `--height` | 480 | Example input height |
| `--width` | 640 | Example input width |
| `--opset` | 17 | ONNX opset version |

## Validation

### Validate Sparse Export (Original vs ONNX vs C++)

```bash
# Test consistency across Original PyTorch, ONNX, and C++ implementations
python export/validate_all_implementations.py --model aliked-n32
python export/validate_all_implementations.py --model aliked-n16rot
```

Tests 64 configurations per model:
- 4 image resolutions (480x640, 333x555, 500x700, 720x1280)
- 4 max_keypoints settings (100, 500, 1000, 2000)
- 4 min_score thresholds (0.1, 0.2, 0.3, 0.5)

Expected results:
- C++ vs ONNX count match: 100%
- Descriptor similarity > 0.93

### Validate Dense Export

```bash
python export/validate_export.py --onnx models/aliked-n32.onnx
```

## C++ Integration

### Sparse Model (Recommended)

```cpp
#include "aliked_inference.hpp"

// Load sparse model
aliked::ALIKEDInference model("aliked-n32_sparse.onnx", false, -1, 0.2, 1000);

// Run inference
cv::Mat image = cv::imread("image.jpg");
aliked::ALIKEDResult result = model.run(image);

// Results are ready to use
// - result.keypoints: vector of (x, y, score) in pixel coordinates
// - result.descriptors: Eigen matrix (N, 128)
// - result.scores: vector of scores
```

### Dense Model

```cpp
#include "aliked_inference.hpp"

// Load dense model
aliked::ALIKEDInference model("aliked-n32_dense.onnx", false, -1, 0.2, 5000);

// Run inference (includes C++ post-processing)
cv::Mat image = cv::imread("image.jpg");
aliked::ALIKEDResult result = model.run(image);
```

## File Reference

| File | Description |
|------|-------------|
| `export_sparse_onnx.py` | Export full pipeline (encoder + DKD + SDDH) |
| `export_onnx.py` | Export encoder only (dense mode) |
| `export_matcher_onnx.py` | Export brute-force matcher to ONNX |
| `brute_force_matcher.py` | PyTorch brute-force matcher module |
| `deform_conv2.py` | ONNX symbolic for deformable convolution |
| `convert_sddh_weights.py` | Convert SDDH weights for dense mode |
| `generate_sparse_reference.py` | Generate reference data for C++ validation |
| `generate_reference.py` | Generate dense reference data |
| `generate_matcher_reference.py` | Generate matcher reference data for C++ validation |
| `validate_all_implementations.py` | Comprehensive validation (Original vs ONNX vs C++) |
| `validate_export.py` | Validate dense export |
| `validate_matcher.py` | Validate matcher ONNX export |
| `validate_dense_sddh.py` | Validate dense SDDH implementation |
| `visualize_keypoints.py` | Visualize keypoint detections |

## Brute-Force Matcher

The brute-force matcher provides feature matching with configurable filtering options. It can be exported to ONNX for deployment alongside the feature extractor.

### Features

- **Cosine similarity threshold** (`min_cossim`): Filter matches below a similarity threshold
- **Lowe's ratio test** (`max_ratio`): Filter ambiguous matches using L2 distance ratio
- **Cross-check** (`cross_check`): Require mutual nearest neighbor matching

### Export Matcher

```bash
python export/export_matcher_onnx.py --output models/brute_force_matcher.onnx --verify
```

Options:
| Option | Default | Description |
|--------|---------|-------------|
| `--output` | `models/brute_force_matcher.onnx` | Output path |
| `--opset` | 17 | ONNX opset version |

### ONNX Model Interface

**Inputs:**
| Name | Type | Shape | Description |
|------|------|-------|-------------|
| `descs1` | float32 | [N1, D] | First descriptor set (L2-normalized) |
| `descs2` | float32 | [N2, D] | Second descriptor set (L2-normalized) |
| `min_cossim` | float32 | scalar | Minimum cosine similarity (0 = disabled) |
| `max_ratio` | float32 | scalar | Maximum L2 ratio (0 = disabled) |
| `cross_check` | int64 | scalar | Enable cross-check (0 or 1) |

**Outputs:**
| Name | Type | Shape | Description |
|------|------|-------|-------------|
| `idx0` | int64 | [M] | Indices into descs1 (M = number of matches) |
| `idx1` | int64 | [M] | Indices into descs2 |
| `scores` | float32 | [M] | Cosine similarity scores |

Note: Output size M is dynamic and varies based on the number of valid matches found.

### Python Usage

```python
from export.brute_force_matcher import BruteForceMatcher, match_features

# Using convenience function
idx0, idx1, scores = match_features(
    descs1, descs2,
    min_cossim=0.5,
    max_ratio=0.8,
    cross_check=True
)

# Using module directly
matcher = BruteForceMatcher()
idx0, idx1, scores = matcher(
    descs1, descs2,
    torch.tensor(0.5),  # min_cossim
    torch.tensor(0.8),  # max_ratio
    torch.tensor(1)     # cross_check
)
```

### C++ Usage

```cpp
#include "matcher.hpp"

// Using ONNX matcher
aliked::BruteForceMatcher matcher("brute_force_matcher.onnx");
auto matches = matcher.match(descs1, descs2, 0.5f, 0.8f, true);

// Using pure C++ matcher (no ONNX dependency)
auto matches = aliked::matchBruteForce(descs1, descs2, 0.5f, 0.8f, true);
```

### Validation

```bash
# Validate ONNX matcher against PyTorch
python export/validate_matcher.py --onnx models/brute_force_matcher.onnx

# Generate C++ reference data
python export/generate_matcher_reference.py --output cpp_test/data/matcher_refs/
```

### Limitations

- ONNX model requires at least 2 descriptors in `descs2` due to TopK operation
- For single-descriptor edge cases, use the pure C++ implementation

## Troubleshooting

### "max_keypoints input not found" or "min_score input not found"

The sparse model expects both `max_keypoints` and `min_score` inputs. Ensure you're providing them:
```python
outputs = session.run(None, {
    'image': image_tensor,
    'max_keypoints': np.array(1000, dtype=np.int64),
    'min_score': np.array(0.2, dtype=np.float32)
})
```

### Low descriptor similarity with dense mode

This is expected. Dense mode uses simplified bilinear sampling instead of SDDH. Use sparse mode for exact descriptor matching.

### Different keypoint counts between original and ONNX

Small differences (5-15%) in keypoint count are normal for images that require padding. This is due to:
1. Soft-argmax refinement affecting which keypoints pass the score threshold
2. Keypoints near image borders being filtered differently

For images with dimensions divisible by 32 (no padding), counts should match exactly.

### CUDA/GPU Support

Both modes support GPU inference via ONNX Runtime CUDA provider:
```cpp
aliked::ALIKEDInference model("model.onnx", true);  // use_gpu=true
```

Requires ONNX Runtime built with CUDA support.
