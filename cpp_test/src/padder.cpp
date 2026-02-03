#include "padder.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>

namespace aliked {

InputPadder::InputPadder(int height, int width, int divis_by)
    : original_height_(height)
    , original_width_(width)
{
    // Calculate padding to make dimensions divisible by divis_by
    // Same logic as Python: pad_ht = (((ht // divis_by) + 1) * divis_by - ht) % divis_by
    int pad_h = ((height / divis_by + 1) * divis_by - height) % divis_by;
    int pad_w = ((width / divis_by + 1) * divis_by - width) % divis_by;

    // Distribute padding evenly on both sides
    pad_top_ = pad_h / 2;
    pad_bottom_ = pad_h - pad_top_;
    pad_left_ = pad_w / 2;
    pad_right_ = pad_w - pad_left_;

    padded_height_ = height + pad_h;
    padded_width_ = width + pad_w;
}

cv::Mat InputPadder::pad(const cv::Mat& input) const {
    if (pad_top_ == 0 && pad_bottom_ == 0 && pad_left_ == 0 && pad_right_ == 0) {
        return input.clone();
    }

    cv::Mat padded;
    // Use BORDER_REPLICATE to match Python's 'replicate' mode
    cv::copyMakeBorder(
        input, padded,
        pad_top_, pad_bottom_, pad_left_, pad_right_,
        cv::BORDER_REPLICATE
    );

    return padded;
}

cv::Mat InputPadder::unpad(const cv::Mat& input) const {
    if (pad_top_ == 0 && pad_bottom_ == 0 && pad_left_ == 0 && pad_right_ == 0) {
        return input.clone();
    }

    int h = input.rows;
    int w = input.cols;

    // Calculate crop region
    int y_start = pad_top_;
    int y_end = h - pad_bottom_;
    int x_start = pad_left_;
    int x_end = w - pad_right_;

    // Handle edge case where padding is 0 on one side
    if (pad_bottom_ == 0) y_end = h;
    if (pad_right_ == 0) x_end = w;

    cv::Rect roi(x_start, y_start, x_end - x_start, y_end - y_start);
    return input(roi).clone();
}

} // namespace aliked
