// CudaNNInference.h
#pragma once

#include <torch/script.h>
#include <vector>
#include <string>
#include <memory>

class CudaNNInference {
public:
    std::vector<torch::jit::Module> models;
    std::vector<torch::Tensor> input_means;
    std::vector<torch::Tensor> input_stds;
    std::vector<torch::Tensor> output_means;
    std::vector<torch::Tensor> output_stds;
    std::vector<std::vector<int>> indices_list;
    int input_dim;
    int total_variables;
    
    void load_normalization_params(const std::string& file_path);
    

    CudaNNInference(const std::string& model_root_dir, int input_dim, int total_variables);
    ~CudaNNInference();
    
    torch::Tensor predictBatch(torch::Tensor& input_tensor, int batch_size);
    
    double* getDeviceResult() const;
};