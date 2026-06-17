#ifndef InferFlameINFERENCE_H
#define InferFlameINFERENCE_H

#include <torch/script.h>
#include <string>
#include <vector>
#include <memory>

struct ModelParams;

class InferFlameInference {
private:
    std::vector<ModelParams> models_params;
    int total_output_dim;
    
    void load_normalization_params(const std::string& file_path, ModelParams& params);
    
    void validate_indices();
    
    torch::Tensor normalize_input(const torch::Tensor& input, const ModelParams& params);
    
    torch::Tensor denormalize_output(const torch::Tensor& output, const ModelParams& params);

public:
    explicit InferFlameInference(const std::string& model_root_dir);
    
    std::vector<float> predict(const std::vector<float>& input_data);
    
    std::vector<std::vector<float>> predictBatch(const std::vector<std::vector<float>>& input_batch);
    
    void print_model_info() const;
    
    std::vector<int> get_all_indices() const;
    
    int get_total_output_dim() const;
    
    int get_model_count() const;
    
    int get_input_dim(int model_index = 0) const;
    
    const std::vector<int>& get_indices(int model_index = 0) const;
};

struct ModelParams {
    torch::jit::script::Module model;
    std::vector<float> input_mean;
    std::vector<float> input_std;
    std::vector<float> output_mean;
    std::vector<float> output_std;
    std::vector<int> indices;
    int input_dim;
    int output_dim;
    std::vector<int> hidden_layers;
};

#endif // InferFlameINFERENCE_H