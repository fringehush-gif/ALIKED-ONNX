#include "post_processing.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace aliked {

PostProcessing::PostProcessing(int radius, int top_k, float scores_th, int n_limit)
    : radius_(radius)
    , top_k_(top_k)
    , scores_th_(scores_th)
    , n_limit_(n_limit)
    , kernel_size_(2 * radius + 1)
    , temperature_(0.1f)
{
    // Precompute hw_grid for soft-argmax
    // Grid coordinates from -radius to +radius
    hw_grid_.resize(kernel_size_ * kernel_size_, 2);

    int idx = 0;
    for (int y = -radius_; y <= radius_; ++y) {
        for (int x = -radius_; x <= radius_; ++x) {
            hw_grid_(idx, 0) = static_cast<float>(x);  // w
            hw_grid_(idx, 1) = static_cast<float>(y);  // h
            ++idx;
        }
    }
}

cv::Mat PostProcessing::simpleNms(const cv::Mat& scores) const {
    // Fast Non-maximum suppression using max pooling
    // Port of Python's simple_nms function

    cv::Mat zeros = cv::Mat::zeros(scores.size(), scores.type());
    cv::Mat max_pooled;

    // Max pooling with kernel_size = 2*radius+1
    int ksize = 2 * radius_ + 1;
    cv::dilate(scores, max_pooled, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(ksize, ksize)));

    // max_mask = scores == max_pool(scores)
    cv::Mat max_mask = (scores == max_pooled);

    // Iterative suppression (2 iterations as in Python)
    for (int iter = 0; iter < 2; ++iter) {
        // Convert mask to float for max pooling
        cv::Mat mask_float;
        max_mask.convertTo(mask_float, CV_32F, 1.0 / 255.0);

        // supp_mask = max_pool(mask) > 0
        cv::Mat supp_pooled;
        cv::dilate(mask_float, supp_pooled, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(ksize, ksize)));
        cv::Mat supp_mask = (supp_pooled > 0);

        // supp_scores = where(supp_mask, 0, scores)
        cv::Mat supp_scores;
        zeros.copyTo(supp_scores);
        scores.copyTo(supp_scores, ~supp_mask);

        // new_max_mask = supp_scores == max_pool(supp_scores)
        cv::Mat new_max_pooled;
        cv::dilate(supp_scores, new_max_pooled, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(ksize, ksize)));
        cv::Mat new_max_mask = (supp_scores == new_max_pooled);

        // max_mask = max_mask | (new_max_mask & ~supp_mask)
        max_mask = max_mask | (new_max_mask & ~supp_mask);
    }

    // Return where(max_mask, scores, 0)
    cv::Mat result;
    zeros.copyTo(result);
    scores.copyTo(result, max_mask);

    return result;
}

std::vector<Keypoint> PostProcessing::detectKeypoints(const cv::Mat& score_map, bool sub_pixel) const {
    int h = score_map.rows;
    int w = score_map.cols;

    // Run NMS
    cv::Mat nms_scores = simpleNms(score_map);

    // Remove border
    nms_scores(cv::Rect(0, 0, w, radius_)) = 0;
    nms_scores(cv::Rect(0, 0, radius_, h)) = 0;
    nms_scores(cv::Rect(0, h - radius_, w, radius_)) = 0;
    nms_scores(cv::Rect(w - radius_, 0, radius_, h)) = 0;

    std::vector<Keypoint> keypoints;

    if (top_k_ > 0) {
        // Top-K mode: find top_k highest scoring points
        std::vector<std::pair<float, cv::Point>> score_points;
        for (int y = 0; y < h; ++y) {
            const float* row = nms_scores.ptr<float>(y);
            for (int x = 0; x < w; ++x) {
                if (row[x] > 0) {
                    score_points.emplace_back(row[x], cv::Point(x, y));
                }
            }
        }

        // Sort by score descending
        std::partial_sort(score_points.begin(),
                          score_points.begin() + std::min(static_cast<size_t>(top_k_), score_points.size()),
                          score_points.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        int n = std::min(static_cast<int>(score_points.size()), top_k_);
        for (int i = 0; i < n; ++i) {
            keypoints.push_back({
                static_cast<float>(score_points[i].second.x),
                static_cast<float>(score_points[i].second.y),
                score_points[i].first
            });
        }
    } else {
        // Threshold mode
        float threshold = scores_th_;
        if (threshold <= 0) {
            // Use mean as threshold
            threshold = static_cast<float>(cv::mean(score_map)[0]);
        }

        std::vector<std::pair<float, cv::Point>> score_points;
        for (int y = 0; y < h; ++y) {
            const float* row = nms_scores.ptr<float>(y);
            for (int x = 0; x < w; ++x) {
                if (row[x] > threshold) {
                    score_points.emplace_back(row[x], cv::Point(x, y));
                }
            }
        }

        // Sort by score descending
        std::sort(score_points.begin(), score_points.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        // Limit to n_limit
        int n = std::min(static_cast<int>(score_points.size()), n_limit_);
        for (int i = 0; i < n; ++i) {
            keypoints.push_back({
                static_cast<float>(score_points[i].second.x),
                static_cast<float>(score_points[i].second.y),
                score_points[i].first
            });
        }
    }

    // Sub-pixel refinement using soft-argmax
    if (sub_pixel && !keypoints.empty()) {
        for (auto& kpt : keypoints) {
            int cx = static_cast<int>(kpt.x);
            int cy = static_cast<int>(kpt.y);

            // Extract patch around keypoint
            Eigen::VectorXf patch_scores(kernel_size_ * kernel_size_);
            int idx = 0;
            float max_val = -std::numeric_limits<float>::infinity();

            for (int dy = -radius_; dy <= radius_; ++dy) {
                for (int dx = -radius_; dx <= radius_; ++dx) {
                    int px = cx + dx;
                    int py = cy + dy;
                    if (px >= 0 && px < w && py >= 0 && py < h) {
                        float val = score_map.at<float>(py, px);
                        patch_scores(idx) = val;
                        max_val = std::max(max_val, val);
                    } else {
                        patch_scores(idx) = 0;
                    }
                    ++idx;
                }
            }

            // Soft-argmax: exp((score - max) / temperature)
            Eigen::VectorXf x_exp = ((patch_scores.array() - max_val) / temperature_).exp();
            float sum_exp = x_exp.sum();

            if (sum_exp > 0) {
                // Compute weighted average offset
                float dx = (x_exp.transpose() * hw_grid_.col(0))(0) / sum_exp;
                float dy = (x_exp.transpose() * hw_grid_.col(1))(0) / sum_exp;

                kpt.x = static_cast<float>(cx) + dx;
                kpt.y = static_cast<float>(cy) + dy;
            }

            // Re-sample score at refined location using bilinear interpolation
            kpt.score = bilinearInterpolate(score_map.ptr<float>(), h, w, kpt.x, kpt.y);
        }
    }

    return keypoints;
}

Eigen::MatrixXf PostProcessing::sampleDescriptors(
    const std::vector<cv::Mat>& descriptor_map,
    const std::vector<Keypoint>& keypoints,
    int height, int width) const
{
    int n_kpts = static_cast<int>(keypoints.size());
    int channels = static_cast<int>(descriptor_map.size());

    if (n_kpts == 0 || channels == 0) {
        return Eigen::MatrixXf(0, channels);
    }

    Eigen::MatrixXf descriptors(n_kpts, channels);

    for (int i = 0; i < n_kpts; ++i) {
        float x = keypoints[i].x;
        float y = keypoints[i].y;

        for (int c = 0; c < channels; ++c) {
            descriptors(i, c) = bilinearInterpolate(
                descriptor_map[c].ptr<float>(), height, width, x, y
            );
        }
    }

    // Normalize descriptors
    normalizeDescriptors(descriptors);

    return descriptors;
}

Eigen::MatrixXf PostProcessing::sampleDescriptors(
    const float* descriptor_data, int channels, int height, int width,
    const std::vector<Keypoint>& keypoints) const
{
    // Sample from dense descriptor map (already has SDDH applied)
    // Simple bilinear interpolation gives descriptors that match Python output
    int n_kpts = static_cast<int>(keypoints.size());

    if (n_kpts == 0 || channels == 0) {
        return Eigen::MatrixXf(0, channels);
    }

    int spatial_size = height * width;
    Eigen::MatrixXf descriptors(n_kpts, channels);

    for (int i = 0; i < n_kpts; ++i) {
        float x = keypoints[i].x;
        float y = keypoints[i].y;

        for (int c = 0; c < channels; ++c) {
            const float* channel_data = descriptor_data + c * spatial_size;
            descriptors(i, c) = bilinearInterpolate(channel_data, height, width, x, y);
        }
    }

    // Normalize descriptors
    normalizeDescriptors(descriptors);

    return descriptors;
}

float bilinearInterpolate(const float* data, int height, int width, float x, float y) {
    // Bilinear interpolation with boundary handling
    int x0 = static_cast<int>(std::floor(x));
    int y0 = static_cast<int>(std::floor(y));
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    // Clamp to valid range
    x0 = std::max(0, std::min(x0, width - 1));
    x1 = std::max(0, std::min(x1, width - 1));
    y0 = std::max(0, std::min(y0, height - 1));
    y1 = std::max(0, std::min(y1, height - 1));

    float dx = x - std::floor(x);
    float dy = y - std::floor(y);

    // Get corner values
    float v00 = data[y0 * width + x0];
    float v01 = data[y0 * width + x1];
    float v10 = data[y1 * width + x0];
    float v11 = data[y1 * width + x1];

    // Interpolate
    float v0 = v00 * (1 - dx) + v01 * dx;
    float v1 = v10 * (1 - dx) + v11 * dx;

    return v0 * (1 - dy) + v1 * dy;
}

void normalizeDescriptors(Eigen::MatrixXf& descriptors) {
    for (int i = 0; i < descriptors.rows(); ++i) {
        float norm = descriptors.row(i).norm();
        if (norm > 1e-8f) {
            descriptors.row(i) /= norm;
        }
    }
}

} // namespace aliked
