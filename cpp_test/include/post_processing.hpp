#pragma once

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <vector>

namespace aliked {

/**
 * Keypoint detection result
 */
struct Keypoint {
    float x;        // x coordinate in pixels
    float y;        // y coordinate in pixels
    float score;    // detection score
};

/**
 * PostProcessing - Implements DKD (Differentiable Keypoint Detection) post-processing.
 *
 * Port of Python's nets/soft_detect.py
 *
 * This class handles:
 * - Non-maximum suppression (simple_nms)
 * - Keypoint detection with soft-argmax refinement
 * - Descriptor sampling via bilinear interpolation from dense descriptor maps
 *
 * Note: The ONNX model now outputs a descriptor_map that already has SDDH applied.
 * Sampling from this map gives descriptors that match the Python implementation.
 */
class PostProcessing {
public:
    /**
     * Constructor.
     *
     * @param radius NMS radius (kernel size = 2 * radius + 1)
     * @param top_k Top-K mode: if > 0, return top_k keypoints; else use threshold
     * @param scores_th Score threshold (used when top_k <= 0)
     * @param n_limit Maximum number of keypoints to return
     */
    PostProcessing(int radius = 2, int top_k = -1, float scores_th = 0.2f, int n_limit = 5000);

    /**
     * Run NMS on score map.
     *
     * @param scores Score map (H, W), single channel float
     * @return NMS-filtered score map
     */
    cv::Mat simpleNms(const cv::Mat& scores) const;

    /**
     * Detect keypoints from score map.
     *
     * @param score_map Score map (H, W), single channel float in [0, 1]
     * @param sub_pixel Whether to apply soft-argmax for sub-pixel refinement
     * @return Vector of detected keypoints with pixel coordinates and scores
     */
    std::vector<Keypoint> detectKeypoints(const cv::Mat& score_map, bool sub_pixel = true) const;

    /**
     * Sample descriptors at keypoint locations using bilinear interpolation.
     *
     * @param feature_map Dense descriptor map (C, H, W) as Eigen matrix where each row is a channel
     *                    This should be the SDDH-processed descriptor_map from ONNX model output
     * @param keypoints Detected keypoints with pixel coordinates
     * @param height Original image height
     * @param width Original image width
     * @return Descriptors matrix (N, C) where N is number of keypoints
     */
    Eigen::MatrixXf sampleDescriptors(
        const std::vector<cv::Mat>& feature_map,
        const std::vector<Keypoint>& keypoints,
        int height, int width) const;

    /**
     * Convenience method to sample from a single feature tensor.
     *
     * @param feature_data Pointer to dense descriptor data in CHW format
     *                     This should be the SDDH-processed descriptor_map from ONNX model output
     * @param channels Number of descriptor channels
     * @param height Descriptor map height
     * @param width Descriptor map width
     * @param keypoints Detected keypoints
     * @return Descriptors matrix (N, C)
     */
    Eigen::MatrixXf sampleDescriptors(
        const float* feature_data, int channels, int height, int width,
        const std::vector<Keypoint>& keypoints) const;

private:
    int radius_;
    int top_k_;
    float scores_th_;
    int n_limit_;
    int kernel_size_;
    float temperature_;

    // Precomputed grid for soft-argmax
    Eigen::MatrixXf hw_grid_;
};

/**
 * Bilinear interpolation at a single point.
 *
 * @param data Pointer to 2D data (H, W)
 * @param height Data height
 * @param width Data width
 * @param x X coordinate (can be fractional)
 * @param y Y coordinate (can be fractional)
 * @return Interpolated value
 */
float bilinearInterpolate(const float* data, int height, int width, float x, float y);

/**
 * Normalize descriptors to unit length.
 *
 * @param descriptors Descriptors matrix (N, C), modified in-place
 */
void normalizeDescriptors(Eigen::MatrixXf& descriptors);

} // namespace aliked
