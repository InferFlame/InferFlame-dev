// CudaNNInference.cpp
#include "CudaNNInference.H"
#include <fstream>
#include <sstream>
#include <iostream>

CudaNNInference::CudaNNInference(const std::string& model_root_dir, int input_dim, int total_variables) 
    : input_dim(input_dim), total_variables(total_variables) {
    
    std::vector<std::string> model_dirs = {
        model_root_dir + "/special_model",
        model_root_dir + "/species_model",
        model_root_dir + "/other_model"
    };
    
    for (const auto& dir : model_dirs) {
        try {
            torch::jit::Module model = torch::jit::load(dir + "/model.pt");
            model.eval();
            model.to(torch::kCUDA);
            models.push_back(model);
            
            load_normalization_params(dir + "/norm_params.txt");
            
            std::cout << "model: " << dir << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "model: " << dir << ", Error: " << e.what() << std::endl;
            throw;
        }
    }
}

CudaNNInference::~CudaNNInference() {
}

void CudaNNInference::load_normalization_params(const std::string& file_path) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        throw std::runtime_error("" + file_path);
    }
    
    std::vector<float> input_mean, input_std, output_mean, output_std;
    std::vector<int> indices;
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
        if (current_section == "input_mean") {
            float value;
            while (iss >> value) input_mean.push_back(value);
        } else if (current_section == "input_std") {
            float value;
            while (iss >> value) input_std.push_back(value);
        } else if (current_section == "output_mean") {
            float value;
            while (iss >> value) output_mean.push_back(value);
        } else if (current_section == "output_std") {
            float value;
            while (iss >> value) output_std.push_back(value);
        } else if (current_section == "indices") {
            int value;
            while (iss >> value) indices.push_back(value);
        }
    }
    
    file.close();
    
    input_means.push_back(torch::tensor(input_mean, torch::dtype(torch::kFloat32).device(torch::kCUDA)).view({1, input_dim}));
    input_stds.push_back(torch::tensor(input_std, torch::dtype(torch::kFloat32).device(torch::kCUDA)).view({1, input_dim}));

    output_means.push_back(
        torch::tensor(output_mean, torch::dtype(torch::kFloat32).device(torch::kCUDA))
        .view({1, static_cast<long>(output_mean.size())})
    );

    output_stds.push_back(
        torch::tensor(output_std, torch::dtype(torch::kFloat32).device(torch::kCUDA))
        .view({1, static_cast<long>(output_std.size())})
    );

    indices_list.push_back(indices);
}

torch::Tensor CudaNNInference::predictBatch(torch::Tensor& input_tensor, int batch_size) {
    input_tensor = input_tensor.to(torch::kCUDA).to(torch::kFloat32);
    
    torch::Tensor merged_result = torch::zeros({batch_size, total_variables}, 
                                              torch::dtype(torch::kFloat64).device(torch::kCUDA));
    
    for (size_t i = 0; i < models.size(); ++i) {
        try {
            auto method = models[i].get_method("forward");
        } catch (const std::exception& e) {
            continue;
        }
        
        torch::Tensor normalized_input;
        try {
            normalized_input = (input_tensor - input_means[i]) / input_stds[i];
        } catch (const std::exception& e) {
            continue;
        }
        
        std::vector<torch::jit::IValue> inputs = {normalized_input};
        
        try {
            torch::Tensor output = models[i].forward(inputs).toTensor();
            
            torch::Tensor denormalized_output = output * output_stds[i] + output_means[i];
            
            torch::Tensor double_output = denormalized_output.to(torch::kFloat64);
            
            auto indices_tensor = torch::tensor(indices_list[i], torch::dtype(torch::kInt64).device(torch::kCUDA));
            
            merged_result.index_put_({torch::indexing::Slice(), indices_tensor}, double_output);
            
        } catch (const std::exception& e) {
            continue;
        }
    }
    
    return merged_result;
}