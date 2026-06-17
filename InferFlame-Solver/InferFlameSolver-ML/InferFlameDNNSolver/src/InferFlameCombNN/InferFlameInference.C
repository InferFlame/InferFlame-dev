#include "InferFlameInference.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <stdexcept>

InferFlameInference::InferFlameInference(const std::string& model_root_dir) : total_output_dim(0) {
    std::vector<std::string> model_dirs = {
        model_root_dir + "/special_model",
        model_root_dir + "/species_model", 
        model_root_dir + "/other_model"
    };
    
    for (const auto& dir : model_dirs) {
        try {
            ModelParams params;
            
            params.model = torch::jit::load(dir + "/model.pt");
            params.model.eval();
            params.model.to(torch::kCPU);
            
            load_normalization_params(dir + "/norm_params.txt", params);
            
            models_params.push_back(params);
            
            std::cout << "model: " << dir << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "model: " << dir << ", Error: " << e.what() << std::endl;
            throw;
        }
    }
    
    total_output_dim = 0;
    for (const auto& params : models_params) {
        total_output_dim += params.output_dim;
        
        if (params.output_dim != static_cast<int>(params.indices.size())) {
            throw std::runtime_error("model output dimension does not match indices");
        }
    }
    
    validate_indices();
}

void InferFlameInference::load_normalization_params(const std::string& file_path, ModelParams& params) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        throw std::runtime_error("" + file_path);
    }
    
    std::string line;
    std::string current_section;
    
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        
        if (line == "input_dim" || line == "output_dim" || 
            line == "input_mean" || line == "input_std" || 
            line == "output_mean" || line == "output_std" || 
            line == "indices" || line == "hidden_layers") {
            current_section = line;
            continue;
        }
        
        std::istringstream iss(line);
        if (current_section == "input_dim") {
            iss >> params.input_dim;
        } else if (current_section == "output_dim") {
            iss >> params.output_dim;
        } else if (current_section == "input_mean") {
            float value;
            while (iss >> value) {
                params.input_mean.push_back(value);
            }
        } else if (current_section == "input_std") {
            float value;
            while (iss >> value) {
                params.input_std.push_back(value);
            }
        } else if (current_section == "output_mean") {
            float value;
            while (iss >> value) {
                params.output_mean.push_back(value);
            }
        } else if (current_section == "output_std") {
            float value;
            while (iss >> value) {
                params.output_std.push_back(value);
            }
        } else if (current_section == "indices") {
            int value;
            while (iss >> value) {
                params.indices.push_back(value);
            }
        } else if (current_section == "hidden_layers") {
            int value;
            while (iss >> value) {
                params.hidden_layers.push_back(value);
            }
        }
    }
    
    file.close();
    
    if (params.input_mean.size() != static_cast<size_t>(params.input_dim) || 
        params.input_std.size() != static_cast<size_t>(params.input_dim) ||
        params.output_mean.size() != static_cast<size_t>(params.output_dim) || 
        params.output_std.size() != static_cast<size_t>(params.output_dim)) {
        throw std::runtime_error("error: " + file_path);
    }
}

void InferFlameInference::validate_indices() {
    std::vector<bool> index_used(total_output_dim, false);
    
    for (const auto& params : models_params) {
        for (int index : params.indices) {
            if (index < 0 || index >= total_output_dim) {
                throw std::runtime_error("" + std::to_string(index));
            }
            if (index_used[index]) {
                throw std::runtime_error("" + std::to_string(index));
            }
            index_used[index] = true;
        }
    }
    
    for (int i = 0; i < total_output_dim; ++i) {
        if (!index_used[i]) {
            throw std::runtime_error("" + std::to_string(i));
        }
    }
}

torch::Tensor InferFlameInference::normalize_input(const torch::Tensor& input, const ModelParams& params) {
    auto mean_tensor = torch::tensor(params.input_mean).view({1, params.input_dim});
    auto std_tensor = torch::tensor(params.input_std).view({1, params.input_dim});
    return (input - mean_tensor) / std_tensor;
}

torch::Tensor InferFlameInference::denormalize_output(const torch::Tensor& output, const ModelParams& params) {
    auto mean_tensor = torch::tensor(params.output_mean).view({1, params.output_dim});
    auto std_tensor = torch::tensor(params.output_std).view({1, params.output_dim});
    return output * std_tensor + mean_tensor;
}

std::vector<float> InferFlameInference::predict(const std::vector<float>& input_data) {
    if (models_params.empty()) {
        throw std::runtime_error("model");
    }
    
    int first_model_input_dim = models_params[0].input_dim;
    if (input_data.size() != static_cast<size_t>(first_model_input_dim)) {
        throw std::runtime_error("dimension: " + 
                                 std::to_string(first_model_input_dim) + 
                                 ", " + std::to_string(input_data.size()));
    }
    
    std::vector<float> result(total_output_dim, 0.0f);
    
    for (const auto& params : models_params) {
        auto options = torch::TensorOptions().dtype(torch::kFloat32);
        torch::Tensor input_tensor = torch::from_blob(const_cast<float*>(input_data.data()), 
                                                     {1, params.input_dim}, options).clone();
        
        input_tensor = normalize_input(input_tensor, params);
        
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(input_tensor);
        
        torch::Tensor output_tensor;
        try {
            output_tensor = const_cast<torch::jit::script::Module&>(params.model).forward(inputs).toTensor();
        } catch (const c10::Error& e) {
            throw std::runtime_error("" + std::string(e.what()));
        }
        
        output_tensor = denormalize_output(output_tensor, params);
        
        auto output_data = output_tensor.data_ptr<float>();
        for (int i = 0; i < params.output_dim; ++i) {
            int target_index = params.indices[i];
            result[target_index] = output_data[i];
        }
    }
    
    return result;
}

std::vector<std::vector<float>> InferFlameInference::predictBatch(const std::vector<std::vector<float>>& input_batch) {
    if (models_params.empty()) {
        throw std::runtime_error("model");
    }
    
    const int batch_size = input_batch.size();
    if (batch_size == 0) {
        return {};
    }
    
    const int first_model_input_dim = models_params[0].input_dim;
    for (const auto& input_data : input_batch) {
        if (input_data.size() != static_cast<size_t>(first_model_input_dim)) {
            throw std::runtime_error("dimension: " + 
                                     std::to_string(first_model_input_dim) + 
                                     ", " + std::to_string(input_data.size()));
        }
    }
    
    std::vector<std::vector<float>> results(batch_size, std::vector<float>(total_output_dim, 0.0f));
    
    for (const auto& params : models_params) {
        torch::Tensor input_tensor = torch::zeros({batch_size, params.input_dim}, torch::kFloat32);
        
        auto accessor = input_tensor.accessor<float, 2>();
        for (int i = 0; i < batch_size; ++i) {
            for (int j = 0; j < params.input_dim; ++j) {
                accessor[i][j] = input_batch[i][j];
            }
        }
        
        input_tensor = normalize_input(input_tensor, params);
        
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(input_tensor);
        
        torch::Tensor output_tensor;
        try {
            output_tensor = const_cast<torch::jit::script::Module&>(params.model).forward(inputs).toTensor();
        } catch (const c10::Error& e) {
            throw std::runtime_error("" + std::string(e.what()));
        }
        
        output_tensor = denormalize_output(output_tensor, params);
        
        auto output_accessor = output_tensor.accessor<float, 2>();
        for (int i = 0; i < batch_size; ++i) {
            for (int j = 0; j < params.output_dim; ++j) {
                int target_index = params.indices[j];
                results[i][target_index] = output_accessor[i][j];
            }
        }
    }
    
    return results;
}

void InferFlameInference::print_model_info() const {
    std::cout << "model:" << std::endl;
    std::cout << "  model: " << models_params.size() << std::endl;
    std::cout << "  dimension: " << total_output_dim << std::endl;
    
    for (size_t i = 0; i < models_params.size(); ++i) {
        const auto& params = models_params[i];
        std::cout << "  model " << i + 1 << ":" << std::endl;
        std::cout << "    dimension: " << params.input_dim << std::endl;
        std::cout << "    dimension: " << params.output_dim << std::endl;
        std::cout << "    Hidden layers: ";
        for (size_t j = 0; j < params.hidden_layers.size(); ++j) {
            std::cout << params.hidden_layers[j];
            if (j < params.hidden_layers.size() - 1) std::cout << " -> ";
        }
        std::cout << std::endl;
        std::cout << "    indices: " << params.indices.size() << std::endl;
    }
}

std::vector<int> InferFlameInference::get_all_indices() const {
    std::vector<int> all_indices(total_output_dim);
    for (int i = 0; i < total_output_dim; ++i) {
        all_indices[i] = i;
    }
    return all_indices;
}

int InferFlameInference::get_total_output_dim() const {
    return total_output_dim;
}

int InferFlameInference::get_model_count() const {
    return models_params.size();
}

int InferFlameInference::get_input_dim(int model_index) const {
    if (model_index < 0 || model_index >= static_cast<int>(models_params.size())) {
        throw std::runtime_error("model");
    }
    return models_params[model_index].input_dim;
}

const std::vector<int>& InferFlameInference::get_indices(int model_index) const {
    if (model_index < 0 || model_index >= static_cast<int>(models_params.size())) {
        throw std::runtime_error("model");
    }
    return models_params[model_index].indices;
}