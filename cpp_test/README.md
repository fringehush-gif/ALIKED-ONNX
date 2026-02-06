# ALIKED C++ Inference

C++ implementation for running ALIKED inference using ONNX Runtime.

## Quick Start

```bash
# Build
cd cpp_test && mkdir build && cd build
cmake .. && make -j4

# Run inference
./aliked_test ../../models/aliked-n32_sparse.onnx --image path/to/image.jpg --n-limit 1000
```

## Supported Models

| Model Type | Description | Recommended |
|------------|-------------|-------------|
| **Sparse** (`*_sparse.onnx`) | Full pipeline in ONNX, minimal C++ post-processing | Yes |
| Dense (`*.onnx`) | Encoder only, full C++ post-processing | No |

**Use sparse models** for best results. They include the complete ALIKED pipeline (encoder + DKD + SDDH) and produce descriptors that exactly match the original PyTorch implementation.

## Dependencies

- CMake >= 3.16
- OpenCV >= 4.0
- Eigen3 >= 3.3
- ONNX Runtime >= 1.10

### Installation

**macOS:**
```bash
brew install cmake opencv eigen onnxruntime
```

**Ubuntu/Debian:**
```bash
sudo apt-get install cmake libopencv-dev libeigen3-dev
# ONNX Runtime: download from https://github.com/microsoft/onnxruntime/releases
```

## Building

```bash
cd cpp_test
mkdir build && cd build
cmake ..
make -j$(nproc)
```

**With CUDA:**
```bash
cmake -DUSE_CUDA=ON ..
```

## Usage

### Command Line

```bash
# Basic inference
./aliked_test <model.onnx> --image <image_path> [options]

# Examples
./aliked_test ../../models/aliked-n32_sparse.onnx --image photo.jpg --n-limit 1000
./aliked_test ../../models/aliked-n32_sparse.onnx --image photo.jpg --output results/
./aliked_test ../../models/aliked-n32_sparse.onnx --validate data/references
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--image <path>` | - | Input image path |
| `--output <dir>` | - | Save visualization to directory |
| `--validate <dir>` | - | Validate against reference .npz files |
| `--validate-matcher <dir> <onnx>` | - | Validate matcher against reference data |
| `--n-limit <n>` | 5000 | Maximum keypoints to return |
| `--threshold <t>` | 0.2 | Minimum score threshold for keypoint detection |
| `--top-k <n>` | -1 | Top-k mode (dense models only) |
| `--gpu` | false | Use CUDA for inference |

### Library Usage

```cpp
#include "aliked_inference.hpp"

int main() {
    // Load sparse model (recommended)
    aliked::ALIKEDInference model(
        "aliked-n32_sparse.onnx",
        false,  // use_gpu
        -1,     // top_k (ignored for sparse)
        0.2f,   // min_score threshold (passed to ONNX model at runtime)
        1000    // n_limit (max keypoints)
    );

    // Run inference
    cv::Mat image = cv::imread("image.jpg");
    aliked::ALIKEDResult result = model.run(image);

    // Access results
    std::cout << "Detected " << result.keypoints.size() << " keypoints\n";

    for (const auto& kpt : result.keypoints) {
        std::cout << "  (" << kpt.x << ", " << kpt.y << ") score=" << kpt.score << "\n";
    }

    // Descriptors: result.descriptors (Eigen::MatrixXf, N x 128)
    // Scores: result.scores (std::vector<float>)

    return 0;
}
```

## Model Types

### Sparse Models (Recommended)

Sparse models (`*_sparse.onnx`) include the complete ALIKED pipeline:
- Encoder (feature extraction)
- DKD (keypoint detection with NMS and soft-argmax)
- SDDH (deformable descriptor head)

**Inputs:**
- `image`: [1, 3, H, W] - RGB image normalized to [0, 1]
- `max_keypoints`: scalar int64 - Maximum keypoints to return
- `min_score`: scalar float32 - Minimum score threshold for detection

**Outputs:**
- `keypoints`: [1, K, 2] - Normalized coordinates [-1, 1]
- `descriptors`: [1, K, 128] - L2-normalized descriptors
- `scores`: [1, K] - Keypoint scores (0 for filtered keypoints)

C++ post-processing:
1. Convert coordinates from [-1, 1] to pixel space
2. Filter keypoints with score <= 0
3. Filter keypoints outside original image bounds

### Dense Models

Dense models (`*.onnx`) export only the encoder. Full post-processing is done in C++.

**Outputs:**
- `descriptor_map`: [1, 128, H, W] - Dense descriptors
- `score_map`: [1, 1, H, W] - Detection scores

C++ post-processing:
1. NMS (non-maximum suppression)
2. Soft-argmax refinement
3. Bilinear descriptor sampling

**Note:** Dense mode uses simplified descriptor sampling (not SDDH), resulting in ~15% descriptor similarity vs original.

## Validation

### Generate Reference Data

```bash
# From ALIKED root directory
python export/generate_sparse_reference.py \
    --onnx models/aliked-n32_sparse.onnx \
    --image-dir cpp_test/data/test_images \
    --output cpp_test/data/references
```

### Run Validation

```bash
./aliked_test ../../models/aliked-n32_sparse.onnx --validate data/references
```

**Expected Results (Sparse Model):**
- Keypoint position error: < 0.01 pixels
- Keypoint count match: 100%
- Descriptor similarity: > 0.99

## Project Structure

```
cpp_test/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── aliked_inference.hpp    # Main inference class
│   ├── post_processing.hpp     # NMS, soft-argmax (dense mode)
│   ├── padder.hpp              # Image padding
│   └── matcher.hpp             # Brute-force feature matcher
├── src/
│   ├── aliked_inference.cpp
│   ├── post_processing.cpp
│   ├── padder.cpp
│   ├── matcher.cpp
│   └── main.cpp
└── data/
    ├── test_images/            # Test images
    ├── references/             # Reference .npz files
    └── matcher_refs/           # Matcher reference .npz files
```

## Brute-Force Matcher

The C++ matcher provides feature matching with the same interface as the ONNX model.

### Features

- **Cosine similarity threshold** (`min_cossim`): Filter matches below a similarity threshold
- **Lowe's ratio test** (`max_ratio`): Filter ambiguous matches using L2 distance ratio
- **Cross-check** (`cross_check`): Require mutual nearest neighbor matching

### ONNX Matcher

```cpp
#include "matcher.hpp"

// Load ONNX matcher model
aliked::BruteForceMatcher matcher("brute_force_matcher.onnx");

// Match descriptors
Eigen::MatrixXf descs1 = /* ... */;  // [N1 x D] L2-normalized
Eigen::MatrixXf descs2 = /* ... */;  // [N2 x D] L2-normalized

auto matches = matcher.match(
    descs1, descs2,
    0.5f,   // min_cossim
    0.8f,   // max_ratio (0 = disabled)
    true    // cross_check
);

for (const auto& m : matches) {
    std::cout << "Match: " << m.idx0 << " -> " << m.idx1
              << " (score=" << m.score << ")\n";
}
```

### Pure C++ Matcher

A pure C++ implementation is available for environments without ONNX Runtime:

```cpp
#include "matcher.hpp"

// No ONNX model required
auto matches = aliked::matchBruteForce(
    descs1, descs2,
    0.5f,   // min_cossim
    0.8f,   // max_ratio
    true    // cross_check
);
```

### Match Structure

```cpp
struct Match {
    int idx0;       // Index in first descriptor set
    int idx1;       // Index in second descriptor set
    float score;    // Cosine similarity score
};
```

### Validation

```bash
# Generate reference data (from ALIKED root)
python export/generate_matcher_reference.py --output cpp_test/data/matcher_refs/

# Run validation
./aliked_test ../../models/aliked-n32.onnx \
    --validate-matcher ../data/matcher_refs/ \
    ../../models/brute_force_matcher.onnx
```

### Limitations

- ONNX matcher requires at least 2 descriptors in `descs2` due to TopK operation
- For single-descriptor edge cases, use `matchBruteForce()` (pure C++ implementation)

## Performance Tips

1. **Use sparse models** - Less C++ code to execute, better descriptor quality
2. **Batch processing** - Reuse the model instance for multiple images
3. **GPU inference** - Use `--gpu` flag with CUDA-enabled ONNX Runtime
4. **Appropriate n_limit** - Set based on your use case (1000-2000 typical)

## Troubleshooting

### "Input max_keypoints not found"

You're using a sparse model but the code is treating it as dense. Ensure `has_max_keypoints_input_` is detected correctly.

### Low descriptor similarity

If using a dense model, ~15% similarity is expected. Switch to sparse model for exact match.

### Keypoints outside image bounds

Sparse models detect keypoints on the padded image. The C++ code filters these automatically. If you see keypoints outside bounds, ensure the filtering logic is applied.
