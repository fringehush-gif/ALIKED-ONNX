#pragma once

#include <opencv2/core.hpp>
#include <tuple>

namespace aliked {

/**
 * InputPadder - Pads images such that dimensions are divisible by a given value.
 *
 * Port of Python's nets/padder.py:InputPadder
 *
 * Usage:
 *   InputPadder padder(height, width, 32);
 *   cv::Mat padded = padder.pad(image);
 *   // ... run inference ...
 *   cv::Mat result = padder.unpad(output);
 */
class InputPadder {
public:
    /**
     * Constructor.
     *
     * @param height Original image height
     * @param width Original image width
     * @param divis_by Divisibility requirement (default: 32 for ALIKED)
     */
    InputPadder(int height, int width, int divis_by = 32);

    /**
     * Pad the input image to be divisible by divis_by.
     *
     * @param input Input image (H, W, C) or (H, W)
     * @return Padded image
     */
    cv::Mat pad(const cv::Mat& input) const;

    /**
     * Remove padding from the output tensor.
     *
     * @param input Padded tensor (can be any number of leading dimensions)
     * @return Unpadded tensor with original spatial dimensions
     */
    cv::Mat unpad(const cv::Mat& input) const;

    /**
     * Get the padded dimensions.
     */
    int getPaddedHeight() const { return padded_height_; }
    int getPaddedWidth() const { return padded_width_; }

    /**
     * Get padding values.
     * @return tuple of (pad_left, pad_right, pad_top, pad_bottom)
     */
    std::tuple<int, int, int, int> getPadding() const {
        return std::make_tuple(pad_left_, pad_right_, pad_top_, pad_bottom_);
    }

private:
    int original_height_;
    int original_width_;
    int padded_height_;
    int padded_width_;
    int pad_left_;
    int pad_right_;
    int pad_top_;
    int pad_bottom_;
};

} // namespace aliked
