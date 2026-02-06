#pragma once

#include <Eigen/Dense>
#include <onnxruntime_cxx_api.h>
#include <memory>
#include <string>
#include <vector>

namespace aliked {

/**
 * Match result structure
 */
struct Match {
    int idx0;       // Index in first descriptor set
    int idx1;       // Index in second descriptor set
    float score;    // Cosine similarity score
};

/**
 * BruteForceMatcher - Brute-force feature matcher using ONNX model.
 *
 * Supports:
 * - Cosine similarity threshold (min_cossim)
 * - Lowe's ratio test (max_ratio)
 * - Cross-check / mutual nearest neighbor (cross_check)
 */
class BruteForceMatcher {
public:
    /**
     * Constructor.
     *
     * @param onnx_model_path Path to ONNX matcher model
     * @param use_gpu Whether to use GPU for inference
     */
    BruteForceMatcher(const std::string& onnx_model_path, bool use_gpu = false);

    /**
     * Check if model is loaded successfully.
     */
    bool isLoaded() const { return session_ != nullptr; }

    /**
     * Match descriptors using ONNX model.
     *
     * @param descs1 First descriptor set [N1 x D], L2-normalized
     * @param descs2 Second descriptor set [N2 x D], L2-normalized
     * @param min_cossim Minimum cosine similarity threshold
     * @param max_ratio Maximum L2 distance ratio (0 = disabled)
     * @param cross_check Whether to require mutual nearest neighbor
     * @return Vector of matches
     */
    std::vector<Match> match(
        const Eigen::MatrixXf& descs1,
        const Eigen::MatrixXf& descs2,
        float min_cossim = 0.0f,
        float max_ratio = 0.0f,
        bool cross_check = false
    );

private:
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::MemoryInfo> memory_info_;

    // Input/output names
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
};

/**
 * Pure C++ brute-force matcher (ONNX-free implementation).
 *
 * This provides a fallback implementation that doesn't require ONNX Runtime.
 * Useful for validation and environments without ONNX support.
 *
 * @param descs1 First descriptor set [N1 x D], L2-normalized
 * @param descs2 Second descriptor set [N2 x D], L2-normalized
 * @param min_cossim Minimum cosine similarity threshold
 * @param max_ratio Maximum L2 distance ratio (0 = disabled)
 * @param cross_check Whether to require mutual nearest neighbor
 * @return Vector of matches
 */
std::vector<Match> matchBruteForce(
    const Eigen::MatrixXf& descs1,
    const Eigen::MatrixXf& descs2,
    float min_cossim = 0.0f,
    float max_ratio = 0.0f,
    bool cross_check = false
);

} // namespace aliked
