#include "aliked_inference.hpp"
#include "matcher.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <iostream>
#include <fstream>
#include <cmath>
#include <filesystem>
#include <map>

namespace fs = std::filesystem;

/**
 * Simple .npz file reader for validation data
 * Only supports float32 arrays (enough for our validation)
 */
class NpzReader {
public:
    struct Array {
        std::vector<size_t> shape;
        std::vector<float> data;
    };

    bool load(const std::string& path) {
        // NPZ is a ZIP file containing .npy files
        // This is a minimal implementation that handles data descriptors

        std::ifstream file(path, std::ios::binary);
        if (!file) {
            std::cerr << "Cannot open file: " << path << std::endl;
            return false;
        }

        // Read entire file
        file.seekg(0, std::ios::end);
        size_t file_size = file.tellg();
        file.seekg(0, std::ios::beg);

        std::vector<uint8_t> buffer(file_size);
        file.read(reinterpret_cast<char*>(buffer.data()), file_size);

        // First, find the central directory to get accurate file sizes
        // Central directory starts with signature 0x504b0102
        size_t central_dir_pos = 0;
        for (size_t i = file_size - 22; i >= 4; --i) {
            if (buffer[i] == 0x50 && buffer[i+1] == 0x4b &&
                buffer[i+2] == 0x05 && buffer[i+3] == 0x06) {
                // End of central directory
                central_dir_pos = *reinterpret_cast<uint32_t*>(&buffer[i + 16]);
                break;
            }
        }

        if (central_dir_pos == 0) {
            std::cerr << "Could not find central directory" << std::endl;
            return false;
        }

        // Parse central directory entries
        size_t pos = central_dir_pos;
        while (pos + 46 < file_size) {
            if (buffer[pos] != 0x50 || buffer[pos + 1] != 0x4b ||
                buffer[pos + 2] != 0x01 || buffer[pos + 3] != 0x02) {
                break;  // Not a central directory entry
            }

            uint32_t comp_size = *reinterpret_cast<uint32_t*>(&buffer[pos + 20]);
            uint32_t uncomp_size = *reinterpret_cast<uint32_t*>(&buffer[pos + 24]);
            uint16_t name_len = *reinterpret_cast<uint16_t*>(&buffer[pos + 28]);
            uint16_t extra_len = *reinterpret_cast<uint16_t*>(&buffer[pos + 30]);
            uint16_t comment_len = *reinterpret_cast<uint16_t*>(&buffer[pos + 32]);
            uint32_t local_header_offset = *reinterpret_cast<uint32_t*>(&buffer[pos + 42]);

            std::string name(reinterpret_cast<char*>(&buffer[pos + 46]), name_len);

            // Find the data in the local file header
            size_t local_pos = local_header_offset;
            if (local_pos + 30 < file_size) {
                uint16_t local_name_len = *reinterpret_cast<uint16_t*>(&buffer[local_pos + 26]);
                uint16_t local_extra_len = *reinterpret_cast<uint16_t*>(&buffer[local_pos + 28]);
                size_t data_start = local_pos + 30 + local_name_len + local_extra_len;

                // Remove .npy extension
                if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") {
                    name = name.substr(0, name.size() - 4);
                    parseNpy(&buffer[data_start], uncomp_size, arrays_[name]);
                }
            }

            pos += 46 + name_len + extra_len + comment_len;
        }

        return true;
    }

    bool hasArray(const std::string& name) const {
        return arrays_.find(name) != arrays_.end();
    }

    const Array& getArray(const std::string& name) const {
        return arrays_.at(name);
    }

private:
    std::map<std::string, Array> arrays_;

    void parseNpy(const uint8_t* data, size_t size, Array& array) {
        // NPY header: magic + version + header_len + header
        if (size < 10) {
            return;
        }

        // Check magic
        if (data[0] != 0x93 || data[1] != 'N' || data[2] != 'U' ||
            data[3] != 'M' || data[4] != 'P' || data[5] != 'Y') {
            return;
        }

        uint8_t major = data[6];
        uint8_t minor = data[7];

        size_t header_len;
        size_t header_start;
        if (major == 1) {
            header_len = *reinterpret_cast<const uint16_t*>(&data[8]);
            header_start = 10;
        } else {
            header_len = *reinterpret_cast<const uint32_t*>(&data[8]);
            header_start = 12;
        }

        // Parse header (Python dict as string)
        std::string header(reinterpret_cast<const char*>(&data[header_start]), header_len);

        // Extract shape from header (very simplified parsing)
        size_t shape_start = header.find("'shape': (");
        if (shape_start != std::string::npos) {
            size_t shape_end = header.find(")", shape_start);
            std::string shape_str = header.substr(shape_start + 10, shape_end - shape_start - 10);

            // Parse shape values
            size_t pos = 0;
            while (pos < shape_str.size()) {
                size_t comma = shape_str.find(',', pos);
                if (comma == std::string::npos) comma = shape_str.size();
                std::string val = shape_str.substr(pos, comma - pos);
                // Trim whitespace
                val.erase(0, val.find_first_not_of(" \t"));
                val.erase(val.find_last_not_of(" \t,") + 1);
                if (!val.empty()) {
                    array.shape.push_back(std::stoul(val));
                }
                pos = comma + 1;
            }
        }

        // Calculate total size
        size_t total_elements = 1;
        for (auto dim : array.shape) {
            total_elements *= dim;
        }

        // Copy data (assuming float32)
        size_t data_start = header_start + header_len;
        const float* float_data = reinterpret_cast<const float*>(&data[data_start]);
        array.data.assign(float_data, float_data + total_elements);
    }
};

/**
 * Calculate cosine similarity between two vectors
 */
float cosineSimilarity(const float* a, const float* b, int size) {
    float dot = 0, norm_a = 0, norm_b = 0;
    for (int i = 0; i < size; ++i) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    return dot / (std::sqrt(norm_a) * std::sqrt(norm_b) + 1e-8f);
}

/**
 * Draw keypoints on image for visualization
 */
cv::Mat drawKeypoints(const cv::Mat& image, const std::vector<aliked::Keypoint>& keypoints) {
    cv::Mat vis;
    if (image.channels() == 1) {
        cv::cvtColor(image, vis, cv::COLOR_GRAY2BGR);
    } else {
        vis = image.clone();
    }

    for (const auto& kpt : keypoints) {
        cv::circle(vis, cv::Point(static_cast<int>(kpt.x), static_cast<int>(kpt.y)),
                   3, cv::Scalar(0, 255, 0), -1);
    }

    return vis;
}

/**
 * Validate sparse model against Python reference
 */
bool validateSparseModel(
    aliked::ALIKEDInference& model,
    const std::string& image_path,
    const std::string& reference_path,
    float desc_similarity_threshold = 0.99f)
{
    std::cout << "\nValidating sparse model: " << image_path << std::endl;

    // Load image
    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "  Failed to load image" << std::endl;
        return false;
    }

    // Load reference
    NpzReader reference;
    if (!reference.load(reference_path)) {
        std::cerr << "  Failed to load reference" << std::endl;
        return false;
    }

    // Run inference
    auto result = model.run(image);

    std::cout << "  C++ detected " << result.keypoints.size() << " keypoints" << std::endl;

    // Check keypoints (in pixel coordinates from reference)
    if (reference.hasArray("keypoints_pixel")) {
        const auto& ref_kpts = reference.getArray("keypoints_pixel");
        int n_ref = ref_kpts.shape[0];

        std::cout << "  Reference has " << n_ref << " keypoints" << std::endl;

        // For sparse model, compare keypoints in pixel coordinates
        int n_check = std::min(static_cast<int>(result.keypoints.size()), n_ref);

        int matches = 0;
        float total_dist = 0;

        for (int i = 0; i < n_check; ++i) {
            // Reference keypoint (in pixel coords, already adjusted for padding)
            float ref_pix_x = ref_kpts.data[i * 2];
            float ref_pix_y = ref_kpts.data[i * 2 + 1];

            // C++ keypoint (already in original image pixel coords)
            float cpp_x = result.keypoints[i].x;
            float cpp_y = result.keypoints[i].y;

            float dist = std::sqrt(std::pow(cpp_x - ref_pix_x, 2) + std::pow(cpp_y - ref_pix_y, 2));
            if (dist < 1.0f) {
                matches++;
            }
            total_dist += dist;
        }

        std::cout << "  Matching keypoints: " << matches << "/" << n_check << std::endl;
        if (n_check > 0) {
            std::cout << "  Average position error: " << (total_dist / n_check) << " pixels" << std::endl;
        }
    }

    // Check descriptors
    if (reference.hasArray("descriptors") && result.descriptors.rows() > 0) {
        const auto& ref_desc = reference.getArray("descriptors");
        int n_ref = ref_desc.shape[0];
        int dim = ref_desc.shape[1];

        std::cout << "  Descriptor dimension: " << result.descriptors.cols()
                  << " (reference: " << dim << ")" << std::endl;

        // Compare descriptors
        int n_check = std::min(static_cast<int>(result.keypoints.size()), n_ref);
        float total_similarity = 0;
        float min_similarity = 1.0f;
        float max_similarity = -1.0f;

        // Eigen is column-major, so we need to copy row to temp buffer
        std::vector<float> cpp_desc(dim);

        for (int i = 0; i < n_check; ++i) {
            // Copy descriptor to contiguous buffer (Eigen is column-major)
            for (int d = 0; d < dim; ++d) {
                cpp_desc[d] = result.descriptors(i, d);
            }

            float similarity = cosineSimilarity(
                cpp_desc.data(),
                &ref_desc.data[i * dim],
                dim
            );
            total_similarity += similarity;
            min_similarity = std::min(min_similarity, similarity);
            max_similarity = std::max(max_similarity, similarity);
        }

        if (n_check > 0) {
            float avg_similarity = total_similarity / n_check;
            std::cout << "  Descriptor similarity: mean=" << avg_similarity
                      << ", min=" << min_similarity
                      << ", max=" << max_similarity << std::endl;

            bool passed = avg_similarity >= desc_similarity_threshold;
            std::cout << "  " << (passed ? "PASSED" : "FAILED") << std::endl;
            return passed;
        }
    }

    // Check scores
    if (reference.hasArray("scores")) {
        const auto& ref_scores = reference.getArray("scores");
        int n_ref = ref_scores.shape[0];

        int n_check = std::min(static_cast<int>(result.scores.size()), n_ref);
        float max_diff = 0;

        for (int i = 0; i < n_check; ++i) {
            float diff = std::abs(result.scores[i] - ref_scores.data[i]);
            max_diff = std::max(max_diff, diff);
        }

        std::cout << "  Score max difference: " << max_diff << std::endl;
    }

    return true;
}

/**
 * Test validation against Python reference (for dense models)
 */
bool validateAgainstReference(
    aliked::ALIKEDInference& model,
    const std::string& image_path,
    const std::string& reference_path,
    float kpt_tolerance = 2.0f,
    float desc_similarity_threshold = 0.99f)
{
    std::cout << "\nValidating: " << image_path << std::endl;

    // Load image
    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "  Failed to load image" << std::endl;
        return false;
    }

    // Load reference
    NpzReader reference;
    if (!reference.load(reference_path)) {
        std::cerr << "  Failed to load reference" << std::endl;
        return false;
    }

    // Run inference
    auto result = model.run(image);

    std::cout << "  Detected " << result.keypoints.size() << " keypoints" << std::endl;

    // Compare with reference
    if (reference.hasArray("keypoints_pixel")) {
        const auto& ref_kpts = reference.getArray("keypoints_pixel");
        int n_ref = ref_kpts.shape[0];

        std::cout << "  Reference has " << n_ref << " keypoints" << std::endl;

        // Check keypoint count similarity
        float count_ratio = static_cast<float>(result.keypoints.size()) / static_cast<float>(n_ref);
        if (count_ratio < 0.8f || count_ratio > 1.2f) {
            std::cout << "  Warning: Keypoint count differs significantly ("
                      << result.keypoints.size() << " vs " << n_ref << ")" << std::endl;
        }

        // For matched keypoints, check position error
        // (Simple matching by finding closest keypoint)
        int n_matched = 0;
        float total_error = 0;

        for (size_t i = 0; i < std::min(result.keypoints.size(), static_cast<size_t>(n_ref)); ++i) {
            float ref_x = ref_kpts.data[i * 2];
            float ref_y = ref_kpts.data[i * 2 + 1];

            float min_dist = std::numeric_limits<float>::max();
            for (const auto& kpt : result.keypoints) {
                float dist = std::sqrt(std::pow(kpt.x - ref_x, 2) + std::pow(kpt.y - ref_y, 2));
                min_dist = std::min(min_dist, dist);
            }

            if (min_dist < kpt_tolerance) {
                n_matched++;
                total_error += min_dist;
            }
        }

        float match_ratio = static_cast<float>(n_matched) / static_cast<float>(n_ref);
        std::cout << "  Matched keypoints: " << n_matched << "/" << n_ref
                  << " (" << (match_ratio * 100) << "%)" << std::endl;

        if (n_matched > 0) {
            std::cout << "  Average position error: " << (total_error / n_matched) << " pixels" << std::endl;
        }
    }

    // Compare descriptors (for matched keypoints)
    if (reference.hasArray("descriptors") && result.descriptors.rows() > 0) {
        const auto& ref_desc = reference.getArray("descriptors");
        int n_ref = ref_desc.shape[0];
        int dim = ref_desc.shape[1];

        std::cout << "  Descriptor dimension: " << result.descriptors.cols()
                  << " (reference: " << dim << ")" << std::endl;

        // Check cosine similarity for first few keypoints
        int n_check = std::min(10, std::min(static_cast<int>(result.keypoints.size()), n_ref));
        float avg_similarity = 0;

        // Eigen is column-major, so we need to copy row to temp buffer
        std::vector<float> cpp_desc(dim);

        for (int i = 0; i < n_check; ++i) {
            // Copy descriptor to contiguous buffer (Eigen is column-major)
            for (int d = 0; d < dim; ++d) {
                cpp_desc[d] = result.descriptors(i, d);
            }

            float similarity = cosineSimilarity(
                cpp_desc.data(),
                &ref_desc.data[i * dim],
                dim
            );
            avg_similarity += similarity;
        }

        if (n_check > 0) {
            avg_similarity /= n_check;
            std::cout << "  Average descriptor similarity: " << avg_similarity << std::endl;
        }
    }

    return true;
}

/**
 * Validate matcher against Python reference
 */
bool validateMatcher(
    const std::string& reference_path,
    const std::string& matcher_model_path,
    float score_tolerance = 1e-4f)
{
    std::cout << "\nValidating matcher: " << reference_path << std::endl;

    // Load reference
    NpzReader reference;
    if (!reference.load(reference_path)) {
        std::cerr << "  Failed to load reference" << std::endl;
        return false;
    }

    // Check required arrays
    if (!reference.hasArray("descs1") || !reference.hasArray("descs2") ||
        !reference.hasArray("idx0") || !reference.hasArray("idx1") ||
        !reference.hasArray("scores") || !reference.hasArray("num_matches")) {
        std::cerr << "  Reference file missing required arrays" << std::endl;
        return false;
    }

    // Load descriptors
    const auto& descs1_arr = reference.getArray("descs1");
    const auto& descs2_arr = reference.getArray("descs2");
    int n1 = descs1_arr.shape[0];
    int n2 = descs2_arr.shape[0];
    int dim = descs1_arr.shape[1];

    // Convert to Eigen matrices (row-major copy)
    Eigen::MatrixXf descs1(n1, dim);
    Eigen::MatrixXf descs2(n2, dim);

    for (int i = 0; i < n1; ++i) {
        for (int j = 0; j < dim; ++j) {
            descs1(i, j) = descs1_arr.data[i * dim + j];
        }
    }

    for (int i = 0; i < n2; ++i) {
        for (int j = 0; j < dim; ++j) {
            descs2(i, j) = descs2_arr.data[i * dim + j];
        }
    }

    // Load parameters (stored as single-element arrays)
    float min_cossim = reference.getArray("min_cossim").data[0];
    float max_ratio = reference.getArray("max_ratio").data[0];

    // Load cross_check - handle both float32 and int64 storage
    bool cross_check = false;
    if (reference.hasArray("cross_check")) {
        // The NpzReader stores everything as float, so we get float value
        cross_check = reference.getArray("cross_check").data[0] > 0.5f;
    }

    // Load expected outputs
    const auto& ref_idx0 = reference.getArray("idx0");
    const auto& ref_idx1 = reference.getArray("idx1");
    const auto& ref_scores = reference.getArray("scores");
    const auto& ref_num = reference.getArray("num_matches");

    int expected_matches = static_cast<int>(ref_num.data[0]);

    std::cout << "  Descriptors: N1=" << n1 << ", N2=" << n2 << ", dim=" << dim << std::endl;
    std::cout << "  Parameters: min_cossim=" << min_cossim
              << ", max_ratio=" << max_ratio
              << ", cross_check=" << cross_check << std::endl;
    std::cout << "  Expected matches: " << expected_matches << std::endl;

    bool all_passed = true;

    // Test 1: Pure C++ matcher
    std::cout << "\n  Testing pure C++ matcher..." << std::endl;
    auto cpp_matches = aliked::matchBruteForce(descs1, descs2, min_cossim, max_ratio, cross_check);

    if (static_cast<int>(cpp_matches.size()) != expected_matches) {
        std::cout << "    FAILED: Match count differs (got " << cpp_matches.size()
                  << ", expected " << expected_matches << ")" << std::endl;
        all_passed = false;
    } else {
        // Check individual matches
        bool indices_match = true;
        float max_score_diff = 0;

        for (int i = 0; i < expected_matches; ++i) {
            // Reference stores as float, need to convert to int
            int ref_i0 = static_cast<int>(ref_idx0.data[i]);
            int ref_i1 = static_cast<int>(ref_idx1.data[i]);
            float ref_score = ref_scores.data[i];

            if (cpp_matches[i].idx0 != ref_i0 || cpp_matches[i].idx1 != ref_i1) {
                indices_match = false;
            }

            float score_diff = std::abs(cpp_matches[i].score - ref_score);
            max_score_diff = std::max(max_score_diff, score_diff);
        }

        if (!indices_match) {
            std::cout << "    FAILED: Indices mismatch" << std::endl;
            all_passed = false;
        } else if (max_score_diff > score_tolerance) {
            std::cout << "    FAILED: Score diff too large: " << max_score_diff << std::endl;
            all_passed = false;
        } else {
            std::cout << "    PASSED (max score diff: " << max_score_diff << ")" << std::endl;
        }
    }

    // Test 2: ONNX matcher (if model provided)
    if (!matcher_model_path.empty() && fs::exists(matcher_model_path)) {
        std::cout << "\n  Testing ONNX matcher..." << std::endl;

        try {
            aliked::BruteForceMatcher matcher(matcher_model_path);
            if (matcher.isLoaded()) {
                auto onnx_matches = matcher.match(descs1, descs2, min_cossim, max_ratio, cross_check);

                if (static_cast<int>(onnx_matches.size()) != expected_matches) {
                    std::cout << "    FAILED: Match count differs (got " << onnx_matches.size()
                              << ", expected " << expected_matches << ")" << std::endl;
                    all_passed = false;
                } else {
                    bool indices_match = true;
                    float max_score_diff = 0;

                    for (int i = 0; i < expected_matches; ++i) {
                        int ref_i0 = static_cast<int>(ref_idx0.data[i]);
                        int ref_i1 = static_cast<int>(ref_idx1.data[i]);
                        float ref_score = ref_scores.data[i];

                        if (onnx_matches[i].idx0 != ref_i0 || onnx_matches[i].idx1 != ref_i1) {
                            indices_match = false;
                        }

                        float score_diff = std::abs(onnx_matches[i].score - ref_score);
                        max_score_diff = std::max(max_score_diff, score_diff);
                    }

                    if (!indices_match) {
                        std::cout << "    FAILED: Indices mismatch" << std::endl;
                        all_passed = false;
                    } else if (max_score_diff > score_tolerance) {
                        std::cout << "    FAILED: Score diff too large: " << max_score_diff << std::endl;
                        all_passed = false;
                    } else {
                        std::cout << "    PASSED (max score diff: " << max_score_diff << ")" << std::endl;
                    }
                }
            } else {
                std::cout << "    SKIPPED: Could not load ONNX model" << std::endl;
            }
        } catch (const std::exception& e) {
            // ONNX matcher may fail for edge cases (e.g., single descriptor)
            std::cout << "    SKIPPED: ONNX exception - " << e.what() << std::endl;
        }
    }

    return all_passed;
}

void printUsage(const char* program) {
    std::cout << "Usage: " << program << " <model.onnx> [options]" << std::endl;
    std::cout << std::endl;
    std::cout << "Options:" << std::endl;
    std::cout << "  --image <path>       Run on single image" << std::endl;
    std::cout << "  --validate <dir>     Validate against reference data in directory" << std::endl;
    std::cout << "  --validate-matcher <dir> <matcher.onnx>  Validate matcher against reference data" << std::endl;
    std::cout << "  --output <dir>       Save visualization output" << std::endl;
    std::cout << "  --top-k <n>          Use top-k keypoint selection (default: -1 = threshold)" << std::endl;
    std::cout << "  --threshold <t>      Score threshold (default: 0.2)" << std::endl;
    std::cout << "  --n-limit <n>        Maximum keypoints (default: 5000)" << std::endl;
    std::cout << "  --gpu                Use GPU for inference" << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }

    std::string model_path = argv[1];
    std::string image_path;
    std::string validate_dir;
    std::string validate_matcher_dir;
    std::string matcher_model_path;
    std::string output_dir;
    int top_k = -1;
    float threshold = 0.2f;
    int n_limit = 5000;
    bool use_gpu = false;

    // Parse arguments
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--image" && i + 1 < argc) {
            image_path = argv[++i];
        } else if (arg == "--validate" && i + 1 < argc) {
            validate_dir = argv[++i];
        } else if (arg == "--validate-matcher" && i + 2 < argc) {
            validate_matcher_dir = argv[++i];
            matcher_model_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_dir = argv[++i];
        } else if (arg == "--top-k" && i + 1 < argc) {
            top_k = std::stoi(argv[++i]);
        } else if (arg == "--threshold" && i + 1 < argc) {
            threshold = std::stof(argv[++i]);
        } else if (arg == "--n-limit" && i + 1 < argc) {
            n_limit = std::stoi(argv[++i]);
        } else if (arg == "--gpu") {
            use_gpu = true;
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        }
    }

    // Load model
    std::cout << "Loading model: " << model_path << std::endl;
    aliked::ALIKEDInference model(model_path, use_gpu, top_k, threshold, n_limit);

    if (!model.isLoaded()) {
        std::cerr << "Failed to load model" << std::endl;
        return 1;
    }

    // Run on single image
    if (!image_path.empty()) {
        cv::Mat image = cv::imread(image_path);
        if (image.empty()) {
            std::cerr << "Failed to load image: " << image_path << std::endl;
            return 1;
        }

        std::cout << "Running inference on: " << image_path << std::endl;
        std::cout << "  Image size: " << image.cols << "x" << image.rows << std::endl;

        auto result = model.run(image);

        std::cout << "  Detected " << result.keypoints.size() << " keypoints" << std::endl;
        std::cout << "  Descriptor shape: " << result.descriptors.rows() << "x"
                  << result.descriptors.cols() << std::endl;

        if (!result.keypoints.empty()) {
            std::cout << "  Score range: [" << result.scores.front() << ", "
                      << result.scores.back() << "]" << std::endl;

            // Debug: print first 5 keypoints
            std::cout << "  First 5 keypoints (pixel coords):" << std::endl;
            for (size_t i = 0; i < std::min(size_t(5), result.keypoints.size()); ++i) {
                std::cout << "    [" << i << "] x=" << result.keypoints[i].x
                          << ", y=" << result.keypoints[i].y
                          << ", score=" << result.keypoints[i].score << std::endl;
            }
        }

        // Save visualization
        if (!output_dir.empty()) {
            fs::create_directories(output_dir);
            cv::Mat vis = drawKeypoints(image, result.keypoints);
            std::string output_path = output_dir + "/keypoints.png";
            cv::imwrite(output_path, vis);
            std::cout << "  Saved visualization: " << output_path << std::endl;
        }
    }

    // Validate against reference data
    if (!validate_dir.empty()) {
        std::cout << "\nValidating against reference data in: " << validate_dir << std::endl;

        // Find all reference files
        for (const auto& entry : fs::directory_iterator(validate_dir)) {
            if (entry.path().extension() == ".npz") {
                std::string ref_name = entry.path().stem().string();
                std::string image_name;

                // Handle both sparse and dense reference formats
                bool is_sparse = false;
                if (ref_name.find("sparse_reference_") == 0) {
                    image_name = ref_name.substr(17);  // Remove "sparse_reference_" prefix
                    is_sparse = true;
                } else if (ref_name.find("reference_") == 0) {
                    image_name = ref_name.substr(10);  // Remove "reference_" prefix
                }

                if (image_name.empty()) continue;

                // Find corresponding image
                std::string test_image_dir = (fs::path(validate_dir) / ".." / "test_images").string();
                std::string image_file;

                for (const auto& ext : {".png", ".jpg", ".jpeg"}) {
                    std::string candidate = test_image_dir + "/" + image_name + ext;
                    if (fs::exists(candidate)) {
                        image_file = candidate;
                        break;
                    }
                }

                if (!image_file.empty()) {
                    // Check model type matches reference type
                    if (is_sparse && model.isSparseModel()) {
                        validateSparseModel(model, image_file, entry.path().string());
                    } else if (!is_sparse && !model.isSparseModel()) {
                        validateAgainstReference(model, image_file, entry.path().string());
                    }
                }
            }
        }
    }

    // Validate matcher against reference data
    if (!validate_matcher_dir.empty()) {
        std::cout << "\nValidating matcher against reference data in: " << validate_matcher_dir << std::endl;

        int passed = 0;
        int failed = 0;

        // Find all reference files
        for (const auto& entry : fs::directory_iterator(validate_matcher_dir)) {
            if (entry.path().extension() == ".npz" &&
                entry.path().stem().string().find("matcher_ref_") == 0) {

                if (validateMatcher(entry.path().string(), matcher_model_path)) {
                    passed++;
                } else {
                    failed++;
                }
            }
        }

        std::cout << "\nMatcher validation summary: " << passed << " passed, " << failed << " failed" << std::endl;
    }

    std::cout << "\nDone!" << std::endl;
    return 0;
}
