#pragma once

#include "padder.hpp"
#include "post_processing.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <Eigen/Dense>

#include <memory>
#include <string>
#include <vector>

namespace aliked {

/**
 * ALIKED inference result
 */
struct ALIKEDResult {
    std::vector<Keypoint> keypoints;      // Detected keypoints with pixel coordinates
    Eigen::MatrixXf descriptors;          // Descriptors (N, D)
    std::vector<float> scores;            // Keypoint scores
    cv::Mat score_map;                    // Full score map (H, W) - only for dense models
};

/**
 * Model type: dense (encoder only) or sparse (full pipeline)
 */
enum class ModelType {
    Dense,   // Outputs: descriptor_map [B,C,H,W], score_map [B,1,H,W]
    Sparse   // Outputs: keypoints [B,K,2], descriptors [B,K,C], scores [B,K]
};

/**
 * ALIKEDInference - Main class for running ALIKED inference with ONNX Runtime.
 *
 * This class handles:
 * - Loading the ONNX model (both dense and sparse variants)
 * - Image preprocessing (padding, normalization)
 * - Running ONNX inference
 * - Post-processing to extract keypoints and descriptors
 *
 * Supports two model types:
 * - Dense: Encoder + DenseSDDH, outputs descriptor_map and score_map
 * - Sparse: Full pipeline (encoder + DKD + SDDH), outputs keypoints, descriptors, scores
 *
 * Usage:
 *   ALIKEDInference aliked("path/to/model.onnx");
 *   cv::Mat image = cv::imread("image.jpg");
 *   ALIKEDResult result = aliked.run(image);
 */
class ALIKEDInference {
public:
    /**
     * Constructor - Load ONNX model.
     *
     * @param model_path Path to ONNX model file
     * @param use_gpu Whether to use GPU for inference (requires CUDA provider)
     * @param top_k Top-K keypoint mode (-1 for threshold mode) - only for dense models
     * @param scores_th Score threshold - only for dense models
     * @param n_limit Maximum number of keypoints - only for dense models
     */
    ALIKEDInference(
        const std::string& model_path,
        bool use_gpu = false,
        int top_k = -1,
        float scores_th = 0.2f,
        int n_limit = 5000
    );

    /**
     * Destructor
     */
    ~ALIKEDInference();

    /**
     * Run inference on an image.
     *
     * @param image Input image (BGR, uint8, any size)
     * @return Inference result with keypoints, descriptors, and scores
     */
    ALIKEDResult run(const cv::Mat& image);

    /**
     * Run only dense feature extraction (no keypoint detection).
     * Only available for dense models.
     *
     * @param image Input image (BGR, uint8)
     * @return Tuple of (descriptor_map, score_map, padder) for external post-processing
     *         descriptor_map already has SDDH applied, so sampling gives final descriptors
     */
    std::tuple<std::vector<float>, std::vector<float>, InputPadder>
    extractDenseFeatures(const cv::Mat& image);

    /**
     * Get model input dimensions.
     */
    int getFeatureDim() const { return feature_dim_; }

    /**
     * Check if model is loaded successfully.
     */
    bool isLoaded() const { return model_loaded_; }

    /**
     * Get model type (dense or sparse).
     */
    ModelType getModelType() const { return model_type_; }

    /**
     * Check if model is sparse.
     */
    bool isSparseModel() const { return model_type_ == ModelType::Sparse; }

private:
    // Preprocess image: BGR to RGB, normalize to [0,1], pad to 32x
    std::vector<float> preprocess(const cv::Mat& image, InputPadder& padder);

    // Run dense ONNX inference
    void runDenseInference(
        const std::vector<float>& input,
        int height, int width,
        std::vector<float>& descriptor_map,
        std::vector<float>& score_map
    );

    // Run sparse ONNX inference
    ALIKEDResult runSparseInference(
        const std::vector<float>& input,
        int height, int width,
        int orig_height, int orig_width
    );

    // ONNX Runtime objects
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::AllocatorWithDefaultOptions> allocator_;

    // Model info
    bool model_loaded_;
    ModelType model_type_;
    int feature_dim_;
    bool has_max_keypoints_input_;  // Whether sparse model accepts max_keypoints as input
    bool has_min_score_input_;      // Whether sparse model accepts min_score as input
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;

    // Post-processing (only for dense models)
    std::unique_ptr<PostProcessing> post_processor_;

    // Parameters
    int top_k_;
    float scores_th_;
    int n_limit_;
};

} // namespace aliked
