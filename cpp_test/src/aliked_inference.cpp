#include "aliked_inference.hpp"

#include <opencv2/imgproc.hpp>
#include <iostream>
#include <stdexcept>
#include <cstring>

namespace aliked {

ALIKEDInference::ALIKEDInference(
    const std::string& model_path,
    bool use_gpu,
    int top_k,
    float scores_th,
    int n_limit)
    : model_loaded_(false)
    , model_type_(ModelType::Dense)
    , feature_dim_(128)  // Default for aliked-n32
    , has_max_keypoints_input_(false)
    , has_min_score_input_(false)
    , top_k_(top_k)
    , scores_th_(scores_th)
    , n_limit_(n_limit)
{
    try {
        // Initialize ONNX Runtime environment
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "aliked");

        // Session options
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        // Add GPU provider if requested
        if (use_gpu) {
#ifdef USE_CUDA
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CUDA(session_options, 0));
            std::cout << "Using CUDA execution provider" << std::endl;
#else
            std::cerr << "Warning: GPU requested but CUDA not available, using CPU" << std::endl;
#endif
        }

        // Load model
        session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), session_options);
        allocator_ = std::make_unique<Ort::AllocatorWithDefaultOptions>();

        // Get input/output names
        size_t num_inputs = session_->GetInputCount();
        size_t num_outputs = session_->GetOutputCount();

        for (size_t i = 0; i < num_inputs; ++i) {
            auto name = session_->GetInputNameAllocated(i, *allocator_);
            input_names_.push_back(strdup(name.get()));
        }

        for (size_t i = 0; i < num_outputs; ++i) {
            auto name = session_->GetOutputNameAllocated(i, *allocator_);
            output_names_.push_back(strdup(name.get()));
        }

        // Detect model type by checking output names
        // Sparse model has outputs: keypoints, descriptors, scores
        // Dense model has outputs: descriptor_map, score_map
        bool has_keypoints_output = false;
        for (const auto& name : output_names_) {
            if (std::strcmp(name, "keypoints") == 0) {
                has_keypoints_output = true;
                break;
            }
        }

        if (has_keypoints_output && num_outputs == 3) {
            model_type_ = ModelType::Sparse;
            // For sparse model, feature dim is from descriptors output shape
            auto output_info = session_->GetOutputTypeInfo(1);  // descriptors is second output
            auto tensor_info = output_info.GetTensorTypeAndShapeInfo();
            auto shape = tensor_info.GetShape();
            if (shape.size() >= 3) {
                feature_dim_ = static_cast<int>(shape[2]);  // [B, K, C]
            }

            // Check if model has max_keypoints and min_score inputs
            for (const auto& name : input_names_) {
                if (std::strcmp(name, "max_keypoints") == 0) {
                    has_max_keypoints_input_ = true;
                }
                if (std::strcmp(name, "min_score") == 0) {
                    has_min_score_input_ = true;
                }
            }
        } else {
            model_type_ = ModelType::Dense;
            // For dense model, feature dim is from descriptor_map output shape
            auto output_info = session_->GetOutputTypeInfo(0);
            auto tensor_info = output_info.GetTensorTypeAndShapeInfo();
            auto shape = tensor_info.GetShape();
            if (shape.size() >= 2) {
                feature_dim_ = static_cast<int>(shape[1]);  // [B, C, H, W]
            }
        }

        std::cout << "ALIKED model loaded: " << model_path << std::endl;
        std::cout << "  Model type: " << (model_type_ == ModelType::Sparse ? "Sparse" : "Dense") << std::endl;
        std::cout << "  Feature dimension: " << feature_dim_ << std::endl;
        if (model_type_ == ModelType::Sparse) {
            if (has_max_keypoints_input_) {
                std::cout << "  Dynamic max_keypoints: yes (using n_limit=" << n_limit_ << ")" << std::endl;
            }
            if (has_min_score_input_) {
                std::cout << "  Dynamic min_score: yes (using scores_th=" << scores_th_ << ")" << std::endl;
            }
        }
        std::cout << "  Inputs: " << num_inputs << ", Outputs: " << num_outputs << std::endl;
        std::cout << "  Input names: ";
        for (size_t i = 0; i < input_names_.size(); ++i) {
            std::cout << input_names_[i];
            if (i < input_names_.size() - 1) std::cout << ", ";
        }
        std::cout << std::endl;
        std::cout << "  Output names: ";
        for (size_t i = 0; i < output_names_.size(); ++i) {
            std::cout << output_names_[i];
            if (i < output_names_.size() - 1) std::cout << ", ";
        }
        std::cout << std::endl;

        model_loaded_ = true;

    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << std::endl;
        model_loaded_ = false;
    } catch (const std::exception& e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        model_loaded_ = false;
    }

    // Initialize post-processor (only used for dense models)
    post_processor_ = std::make_unique<PostProcessing>(2, top_k_, scores_th_, n_limit_);
}

ALIKEDInference::~ALIKEDInference() {
    // Free allocated names
    for (auto name : input_names_) {
        free(const_cast<char*>(name));
    }
    for (auto name : output_names_) {
        free(const_cast<char*>(name));
    }
}

std::vector<float> ALIKEDInference::preprocess(const cv::Mat& image, InputPadder& padder) {
    cv::Mat rgb, normalized, padded;

    // BGR to RGB
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);

    // Convert to float and normalize to [0, 1]
    rgb.convertTo(normalized, CV_32F, 1.0 / 255.0);

    // Pad to be divisible by 32
    padded = padder.pad(normalized);

    int h = padded.rows;
    int w = padded.cols;
    int c = padded.channels();

    // Convert to CHW format (NCHW for batch size 1)
    std::vector<float> input(c * h * w);

    for (int y = 0; y < h; ++y) {
        const float* row = padded.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            for (int ch = 0; ch < c; ++ch) {
                // CHW layout
                input[ch * h * w + y * w + x] = row[x * c + ch];
            }
        }
    }

    return input;
}

void ALIKEDInference::runDenseInference(
    const std::vector<float>& input,
    int height, int width,
    std::vector<float>& descriptor_map,
    std::vector<float>& score_map)
{
    if (!model_loaded_) {
        throw std::runtime_error("Model not loaded");
    }

    if (model_type_ != ModelType::Dense) {
        throw std::runtime_error("runDenseInference called on sparse model");
    }

    // Create input tensor
    std::vector<int64_t> input_shape = {1, 3, height, width};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        const_cast<float*>(input.data()),
        input.size(),
        input_shape.data(),
        input_shape.size()
    );

    // Run inference
    auto output_tensors = session_->Run(
        Ort::RunOptions{nullptr},
        input_names_.data(),
        &input_tensor,
        1,
        output_names_.data(),
        output_names_.size()
    );

    // Extract descriptor map (B, D, H, W) - dense descriptors with SDDH applied
    auto* descriptor_data = output_tensors[0].GetTensorMutableData<float>();
    auto descriptor_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    int desc_size = 1;
    for (auto dim : descriptor_shape) {
        desc_size *= static_cast<int>(dim);
    }
    descriptor_map.assign(descriptor_data, descriptor_data + desc_size);

    // Extract score map (B, 1, H, W)
    auto* score_data = output_tensors[1].GetTensorMutableData<float>();
    auto score_shape = output_tensors[1].GetTensorTypeAndShapeInfo().GetShape();
    int score_size = 1;
    for (auto dim : score_shape) {
        score_size *= static_cast<int>(dim);
    }
    score_map.assign(score_data, score_data + score_size);
}

ALIKEDResult ALIKEDInference::runSparseInference(
    const std::vector<float>& input,
    int height, int width,
    int orig_height, int orig_width)
{
    if (!model_loaded_) {
        throw std::runtime_error("Model not loaded");
    }

    if (model_type_ != ModelType::Sparse) {
        throw std::runtime_error("runSparseInference called on dense model");
    }

    ALIKEDResult result;

    // Create input tensor
    std::vector<int64_t> input_shape = {1, 3, height, width};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        const_cast<float*>(input.data()),
        input.size(),
        input_shape.data(),
        input_shape.size()
    );

    // Prepare input tensors
    std::vector<Ort::Value> input_tensors;
    input_tensors.push_back(std::move(input_tensor));

    // Add max_keypoints input if model supports it
    int64_t max_keypoints_value = static_cast<int64_t>(n_limit_);
    std::vector<int64_t> max_kpts_shape = {};  // Scalar
    if (has_max_keypoints_input_) {
        Ort::Value max_kpts_tensor = Ort::Value::CreateTensor<int64_t>(
            memory_info,
            &max_keypoints_value,
            1,
            max_kpts_shape.data(),
            max_kpts_shape.size()
        );
        input_tensors.push_back(std::move(max_kpts_tensor));
    }

    // Add min_score input if model supports it
    float min_score_value = scores_th_;
    std::vector<int64_t> min_score_shape = {};  // Scalar
    if (has_min_score_input_) {
        Ort::Value min_score_tensor = Ort::Value::CreateTensor<float>(
            memory_info,
            &min_score_value,
            1,
            min_score_shape.data(),
            min_score_shape.size()
        );
        input_tensors.push_back(std::move(min_score_tensor));
    }

    // Run inference
    auto output_tensors = session_->Run(
        Ort::RunOptions{nullptr},
        input_names_.data(),
        input_tensors.data(),
        input_tensors.size(),
        output_names_.data(),
        output_names_.size()
    );

    // Extract keypoints [B, K, 2] in normalized [-1, 1] coordinates
    auto* kpt_data = output_tensors[0].GetTensorMutableData<float>();
    auto kpt_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    int num_keypoints = static_cast<int>(kpt_shape[1]);

    // Extract descriptors [B, K, C]
    auto* desc_data = output_tensors[1].GetTensorMutableData<float>();
    auto desc_shape = output_tensors[1].GetTensorTypeAndShapeInfo().GetShape();
    int desc_dim = static_cast<int>(desc_shape[2]);

    // Extract scores [B, K]
    auto* score_data = output_tensors[2].GetTensorMutableData<float>();

    // Convert keypoints from normalized [-1, 1] to pixel coordinates
    // Note: Keypoints are computed on padded image, so we need to adjust
    float pad_w = static_cast<float>(width - 1);
    float pad_h = static_cast<float>(height - 1);

    result.keypoints.reserve(num_keypoints);
    result.scores.reserve(num_keypoints);

    // Calculate padding offsets (same as InputPadder)
    int pad_left = (width - orig_width) / 2;
    int pad_top = (height - orig_height) / 2;

    for (int i = 0; i < num_keypoints; ++i) {
        float norm_x = kpt_data[i * 2];
        float norm_y = kpt_data[i * 2 + 1];
        float score = score_data[i];

        // ONNX model zeros scores for keypoints below threshold, so filter by > 0
        if (score <= 0.0f) {
            continue;
        }

        // Convert from [-1, 1] to pixel coordinates in padded image
        float pix_x = (norm_x + 1.0f) * 0.5f * pad_w;
        float pix_y = (norm_y + 1.0f) * 0.5f * pad_h;

        // Adjust for padding to get coordinates in original image
        pix_x -= static_cast<float>(pad_left);
        pix_y -= static_cast<float>(pad_top);

        // Skip keypoints outside original image bounds
        if (pix_x < 0 || pix_x >= orig_width || pix_y < 0 || pix_y >= orig_height) {
            continue;
        }

        Keypoint kpt;
        kpt.x = pix_x;
        kpt.y = pix_y;
        kpt.score = score;
        result.keypoints.push_back(kpt);
        result.scores.push_back(score);
    }

    // Copy descriptors for valid keypoints
    result.descriptors.resize(result.keypoints.size(), desc_dim);
    int valid_idx = 0;
    for (int i = 0; i < num_keypoints; ++i) {
        float norm_x = kpt_data[i * 2];
        float norm_y = kpt_data[i * 2 + 1];
        float score = score_data[i];

        // Apply same filters as keypoint loop
        if (score <= 0.0f) {
            continue;
        }

        float pix_x = (norm_x + 1.0f) * 0.5f * pad_w - static_cast<float>(pad_left);
        float pix_y = (norm_y + 1.0f) * 0.5f * pad_h - static_cast<float>(pad_top);

        if (pix_x >= 0 && pix_x < orig_width && pix_y >= 0 && pix_y < orig_height) {
            for (int d = 0; d < desc_dim; ++d) {
                result.descriptors(valid_idx, d) = desc_data[i * desc_dim + d];
            }
            valid_idx++;
        }
    }

    return result;
}

std::tuple<std::vector<float>, std::vector<float>, InputPadder>
ALIKEDInference::extractDenseFeatures(const cv::Mat& image) {
    if (model_type_ != ModelType::Dense) {
        throw std::runtime_error("extractDenseFeatures only available for dense models");
    }

    int h = image.rows;
    int w = image.cols;

    InputPadder padder(h, w, 32);
    std::vector<float> input = preprocess(image, padder);

    std::vector<float> descriptor_map, score_map;
    runDenseInference(input, padder.getPaddedHeight(), padder.getPaddedWidth(), descriptor_map, score_map);

    return std::make_tuple(std::move(descriptor_map), std::move(score_map), padder);
}

ALIKEDResult ALIKEDInference::run(const cv::Mat& image) {
    int orig_h = image.rows;
    int orig_w = image.cols;

    InputPadder padder(orig_h, orig_w, 32);
    std::vector<float> input = preprocess(image, padder);

    int padded_h = padder.getPaddedHeight();
    int padded_w = padder.getPaddedWidth();

    if (model_type_ == ModelType::Sparse) {
        // Sparse model: directly get keypoints, descriptors, scores
        return runSparseInference(input, padded_h, padded_w, orig_h, orig_w);
    } else {
        // Dense model: extract features, detect keypoints, sample descriptors
        ALIKEDResult result;

        std::vector<float> descriptor_map, score_map_vec;
        runDenseInference(input, padded_h, padded_w, descriptor_map, score_map_vec);

        // Convert score map to cv::Mat for post-processing
        cv::Mat score_map_padded(padded_h, padded_w, CV_32F, score_map_vec.data());

        // Unpad score map
        cv::Mat score_map_unpadded = padder.unpad(score_map_padded);
        result.score_map = score_map_unpadded.clone();

        // Detect keypoints on unpadded score map
        result.keypoints = post_processor_->detectKeypoints(score_map_unpadded, true);

        // Adjust keypoint coordinates for padding
        auto [pad_left, pad_right, pad_top, pad_bottom] = padder.getPadding();

        // Adjust keypoints to padded coordinates for sampling
        std::vector<Keypoint> keypoints_padded = result.keypoints;
        for (auto& kpt : keypoints_padded) {
            kpt.x += static_cast<float>(pad_left);
            kpt.y += static_cast<float>(pad_top);
        }

        // Sample descriptors from padded descriptor map
        result.descriptors = post_processor_->sampleDescriptors(
            descriptor_map.data(), feature_dim_, padded_h, padded_w, keypoints_padded
        );

        // Extract scores
        result.scores.reserve(result.keypoints.size());
        for (const auto& kpt : result.keypoints) {
            result.scores.push_back(kpt.score);
        }

        return result;
    }
}

} // namespace aliked
