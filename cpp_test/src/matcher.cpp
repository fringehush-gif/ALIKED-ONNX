#include "matcher.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace aliked {

BruteForceMatcher::BruteForceMatcher(const std::string& onnx_model_path, bool use_gpu) {
    try {
        // Initialize ONNX Runtime
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "BruteForceMatcher");

        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        if (use_gpu) {
#ifdef USE_CUDA
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CUDA(session_options, 0));
#else
            std::cerr << "Warning: CUDA not available, using CPU" << std::endl;
#endif
        }

        // Load model
        session_ = std::make_unique<Ort::Session>(*env_, onnx_model_path.c_str(), session_options);

        // Create memory info
        memory_info_ = std::make_unique<Ort::MemoryInfo>(
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)
        );

        // Get input/output names
        Ort::AllocatorWithDefaultOptions allocator;

        size_t num_inputs = session_->GetInputCount();
        input_names_.resize(num_inputs);
        for (size_t i = 0; i < num_inputs; ++i) {
            auto name = session_->GetInputNameAllocated(i, allocator);
            char* name_copy = new char[strlen(name.get()) + 1];
            strcpy(name_copy, name.get());
            input_names_[i] = name_copy;
        }

        size_t num_outputs = session_->GetOutputCount();
        output_names_.resize(num_outputs);
        for (size_t i = 0; i < num_outputs; ++i) {
            auto name = session_->GetOutputNameAllocated(i, allocator);
            char* name_copy = new char[strlen(name.get()) + 1];
            strcpy(name_copy, name.get());
            output_names_[i] = name_copy;
        }

        std::cout << "Loaded matcher model: " << onnx_model_path << std::endl;

    } catch (const Ort::Exception& e) {
        std::cerr << "Failed to load ONNX model: " << e.what() << std::endl;
        session_.reset();
    }
}

std::vector<Match> BruteForceMatcher::match(
    const Eigen::MatrixXf& descs1,
    const Eigen::MatrixXf& descs2,
    float min_cossim,
    float max_ratio,
    bool cross_check
) {
    std::vector<Match> matches;

    if (!session_) {
        std::cerr << "Matcher model not loaded" << std::endl;
        return matches;
    }

    int n1 = static_cast<int>(descs1.rows());
    int n2 = static_cast<int>(descs2.rows());
    int dim = static_cast<int>(descs1.cols());

    if (n1 == 0 || n2 == 0 || dim == 0) {
        return matches;
    }

    if (descs2.cols() != dim) {
        std::cerr << "Descriptor dimensions don't match" << std::endl;
        return matches;
    }

    // Prepare input tensors
    // Note: Eigen is column-major, but we need row-major for ONNX
    // Copy to row-major buffers
    std::vector<float> descs1_data(n1 * dim);
    std::vector<float> descs2_data(n2 * dim);

    for (int i = 0; i < n1; ++i) {
        for (int j = 0; j < dim; ++j) {
            descs1_data[i * dim + j] = descs1(i, j);
        }
    }

    for (int i = 0; i < n2; ++i) {
        for (int j = 0; j < dim; ++j) {
            descs2_data[i * dim + j] = descs2(i, j);
        }
    }

    // Scalar parameters
    float min_cossim_val = min_cossim;
    float max_ratio_val = max_ratio;
    int64_t cross_check_val = cross_check ? 1 : 0;

    // Create input tensors
    std::vector<int64_t> descs1_shape = {n1, dim};
    std::vector<int64_t> descs2_shape = {n2, dim};
    std::vector<int64_t> scalar_float_shape = {};
    std::vector<int64_t> scalar_int_shape = {};

    std::vector<Ort::Value> input_tensors;
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
        *memory_info_, descs1_data.data(), descs1_data.size(),
        descs1_shape.data(), descs1_shape.size()
    ));
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
        *memory_info_, descs2_data.data(), descs2_data.size(),
        descs2_shape.data(), descs2_shape.size()
    ));
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
        *memory_info_, &min_cossim_val, 1,
        scalar_float_shape.data(), scalar_float_shape.size()
    ));
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
        *memory_info_, &max_ratio_val, 1,
        scalar_float_shape.data(), scalar_float_shape.size()
    ));
    input_tensors.push_back(Ort::Value::CreateTensor<int64_t>(
        *memory_info_, &cross_check_val, 1,
        scalar_int_shape.data(), scalar_int_shape.size()
    ));

    // Run inference
    auto output_tensors = session_->Run(
        Ort::RunOptions{nullptr},
        input_names_.data(), input_tensors.data(), input_tensors.size(),
        output_names_.data(), output_names_.size()
    );

    // Extract outputs (dynamic size - get count from tensor shape)
    const int64_t* idx0_data = output_tensors[0].GetTensorData<int64_t>();
    const int64_t* idx1_data = output_tensors[1].GetTensorData<int64_t>();
    const float* scores_data = output_tensors[2].GetTensorData<float>();

    // Get number of matches from output tensor shape
    auto idx0_info = output_tensors[0].GetTensorTypeAndShapeInfo();
    auto idx0_shape = idx0_info.GetShape();
    int num_matches = idx0_shape.empty() ? 0 : static_cast<int>(idx0_shape[0]);

    // Build match list
    matches.reserve(num_matches);
    for (int i = 0; i < num_matches; ++i) {
        Match m;
        m.idx0 = static_cast<int>(idx0_data[i]);
        m.idx1 = static_cast<int>(idx1_data[i]);
        m.score = scores_data[i];
        matches.push_back(m);
    }

    return matches;
}


// Pure C++ implementation (ONNX-free)
std::vector<Match> matchBruteForce(
    const Eigen::MatrixXf& descs1,
    const Eigen::MatrixXf& descs2,
    float min_cossim,
    float max_ratio,
    bool cross_check
) {
    std::vector<Match> matches;

    int n1 = static_cast<int>(descs1.rows());
    int n2 = static_cast<int>(descs2.rows());

    if (n1 == 0 || n2 == 0) {
        return matches;
    }

    // Compute cosine similarity matrix: [N1 x N2]
    // For L2-normalized descriptors, dot product = cosine similarity
    Eigen::MatrixXf cossim = descs1 * descs2.transpose();

    // Find best and second-best matches for each descriptor in descs1
    std::vector<int> match12(n1);      // Best match index in descs2 for each desc in descs1
    std::vector<float> best_scores(n1);
    std::vector<float> second_scores(n1);

    for (int i = 0; i < n1; ++i) {
        float best = -std::numeric_limits<float>::infinity();
        float second = -std::numeric_limits<float>::infinity();
        int best_idx = 0;

        for (int j = 0; j < n2; ++j) {
            float sim = cossim(i, j);
            if (sim > best) {
                second = best;
                best = sim;
                best_idx = j;
            } else if (sim > second) {
                second = sim;
            }
        }

        match12[i] = best_idx;
        best_scores[i] = best;
        second_scores[i] = (n2 >= 2) ? second : best;
    }

    // Find best matches from descs2 -> descs1 (for cross-check)
    std::vector<int> match21(n2);
    for (int j = 0; j < n2; ++j) {
        float best = -std::numeric_limits<float>::infinity();
        int best_idx = 0;

        for (int i = 0; i < n1; ++i) {
            float sim = cossim(i, j);
            if (sim > best) {
                best = sim;
                best_idx = i;
            }
        }

        match21[j] = best_idx;
    }

    // Apply filters and collect matches
    for (int i = 0; i < n1; ++i) {
        float best = best_scores[i];
        float second = second_scores[i];
        int match_idx = match12[i];

        // 1. Cosine similarity threshold
        if (best < min_cossim) {
            continue;
        }

        // 2. Ratio test (if enabled)
        if (max_ratio > 0) {
            // L2 distance ratio: sqrt((1-best)/(1-second+eps))
            float l2_ratio = std::sqrt((1.0f - best) / (1.0f - second + 1e-8f));
            if (l2_ratio >= max_ratio) {
                continue;
            }
        }

        // 3. Cross-check (if enabled)
        if (cross_check) {
            if (match21[match_idx] != i) {
                continue;
            }
        }

        // Match passed all filters
        Match m;
        m.idx0 = i;
        m.idx1 = match_idx;
        m.score = best;
        matches.push_back(m);
    }

    return matches;
}

} // namespace aliked
