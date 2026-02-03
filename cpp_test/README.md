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
│   └── padder.hpp              # Image padding
├── src/
│   ├── aliked_inference.cpp
│   ├── post_processing.cpp
│   ├── padder.cpp
│   └── main.cpp
└── data/
    ├── test_images/            # Test images
    └── references/             # Reference .npz files
```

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
