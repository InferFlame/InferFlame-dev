#include "InferFlameManagerNNCPU.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <stdexcept>
#include <iomanip>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <algorithm>

namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    std::cout << "=== InferFlame Interpolation Program Starting ===\n";
    
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] 
                  << " <database_path> <control_var1> [control_var2...] <model_root_dir>\n"
                  << "Note: Number of control variables must match database dimensions!!!\n"
                  << "Example: " << argv[0] << " database.h5 0.5 0.3 0.2 ./models\n";
        return 1;
    }

    try {
        const std::string dbPath = argv[1];
        
        std::cout << "[DEBUG] Database path: " << dbPath << std::endl;
        
        if (!fs::exists(dbPath)) {
            throw std::runtime_error("Database file does not exist: " + dbPath);
        }
        std::cout << "[DEBUG] Database file exists: YES" << std::endl;

        std::vector<double> controlVars;
        std::cout << "[DEBUG] Control variables provided: " << (argc - 3) << std::endl;
        
        for (int i = 2; i < argc - 1; ++i) {
            try {
                double value = std::stod(argv[i]);
                controlVars.push_back(value);
                std::cout << "[DEBUG] Control var " << (i-1) << ": " << argv[i] << " -> " << value << std::endl;
            } catch (const std::exception& e) {
                throw std::runtime_error("Invalid control variable #" + 
                    std::to_string(i-1) + ": '" + argv[i] + "' - " + e.what());
            }
        }

        const std::string model_root_dir = argv[argc - 1];
        std::cout << "[DEBUG] Model root directory: " << model_root_dir << std::endl;
        
        if (!fs::exists(model_root_dir)) {
            std::cout << "[WARNING] Model root directory does not exist: " << model_root_dir << std::endl;
        } else {
            std::cout << "[DEBUG] Model root directory exists: YES" << std::endl;
        }

        std::cout << "[DEBUG] Starting InferFlame Manager initialization..." << std::endl;
        
        auto t1 = std::chrono::high_resolution_clock::now();
        InferFlameManagerNNCPU manager(dbPath, model_root_dir);
        auto t2 = std::chrono::high_resolution_clock::now();

        std::cout << "[DEBUG] InferFlame Manager initialized successfully" << std::endl;
        std::cout << "[DEBUG] Database dimensions: " << manager.numDimensions << std::endl;
        std::cout << "[DEBUG] Number of variables: " << manager.numVariables << std::endl;
        
        if (controlVars.size() != manager.numDimensions) {
            throw std::runtime_error("Control variables count mismatch! Expected: " + 
                                   std::to_string(manager.numDimensions) + 
                                   ", Got: " + std::to_string(controlVars.size()));
        }

        std::cout << "[DEBUG] Starting InferFlame interpolation..." << std::endl;
        
        auto t3 = std::chrono::high_resolution_clock::now();
        std::vector<double> InferFlame_results = manager.interpolate(controlVars);
        auto t4 = std::chrono::high_resolution_clock::now();

        std::cout << "[DEBUG] InferFlame interpolation completed, results count: " << InferFlame_results.size() << std::endl;
        
        std::cout << "\n[DEBUG] Starting InferFlame batch interpolation..." << std::endl;
        
        const int batchSize = 5;
        std::vector<std::vector<double>> batchInput;
        for (int i = 0; i < batchSize; i++) {
            batchInput.push_back(controlVars);
        }
        
        auto t5 = std::chrono::high_resolution_clock::now();
        auto batchResults = manager.interpolateBatch(batchInput);
        auto t6 = std::chrono::high_resolution_clock::now();
        
        std::cout << "[DEBUG] InferFlame batch interpolation completed, batch size: " << batchResults.size() << std::endl;
        
        bool resultsMatch = true;
        for (int i = 0; i < batchSize; i++) {
            if (batchResults[i] != InferFlame_results) {
                resultsMatch = false;
                std::cout << "[WARNING] Batch result #" << i << " differs from single sample result!" << std::endl;
            }
        }
        
        if (resultsMatch) {
            std::cout << "[DEBUG] Batch results match single sample results" << std::endl;
        }

        auto init_time = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1);
        auto InferFlame_time = std::chrono::duration_cast<std::chrono::microseconds>(t4 - t3);
        auto batch_time = std::chrono::duration_cast<std::chrono::microseconds>(t6 - t5);
        auto total_time = std::chrono::duration_cast<std::chrono::milliseconds>(t6 - t1);

        std::cout << "\n=== InferFlame Interpolation Results ===\n"
                  << "Database: " << dbPath << "\n"
                  << "Dimensions: " << manager.numDimensions << "\n"
                  << "Variables: " << manager.numVariables << "\n"
                  << "Input Parameters:\n";
        
        for (size_t i = 0; i < controlVars.size(); ++i) {
            std::string varName = (i < manager.variableNames.size()) ? 
                                 manager.variableNames[i] : "Unknown_" + std::to_string(i);
            std::cout << "  " << std::setw(15) << std::left 
                      << varName << ": " 
                      << std::fixed << std::setprecision(6)
                      << controlVars[i] << "\n";
        }

        std::cout << "\nInferFlame Output Results:\n";
        for (size_t i = 0; i < InferFlame_results.size(); ++i) {
            size_t nameIndex = manager.numDimensions + i;
            std::string varName = (nameIndex < manager.variableNames.size()) ? 
                                 manager.variableNames[nameIndex] : "Output_" + std::to_string(i);
            std::cout << "  " << std::setw(15) << std::left 
                      << varName << ": "
                      << std::scientific << std::setprecision(6)
                      << InferFlame_results[i] << "\n";
        }

        std::cout << "\nBatch Performance:\n"
                  << "  Batch Size:         " << batchSize << "\n"
                  << "  Batch Time:         " << batch_time.count() << " us\n"
                  << "  Avg Time per Sample: " 
                  << std::fixed << std::setprecision(2)
                  << static_cast<double>(batch_time.count()) / batchSize << " us\n";

        std::cout << "\nPerformance Comparison:\n"
                  << "  Single Sample Time: " << InferFlame_time.count() << " us\n"
                  << "  Batch Time per Sample: " 
                  << std::fixed << std::setprecision(2)
                  << static_cast<double>(batch_time.count()) / batchSize << " us\n"
                  << "  Speedup Factor:     " 
                  << std::fixed << std::setprecision(2)
                  << static_cast<double>(InferFlame_time.count()) / (static_cast<double>(batch_time.count()) / batchSize) 
                  << "x\n";

        std::cout << "\nOverall Performance:\n"
                  << "  InferFlame Initialization: " << init_time.count() << " ms\n"
                  << "  InferFlame Calculation:    " << InferFlame_time.count() << " us\n"
                  << "  Batch Calculation:  " << batch_time.count() << " us\n"
                  << "  Total Time:         " << total_time.count() << " ms\n"
                  << "=================================\n";

        std::cout << "\n=== Batch Interpolation Results ===\n"
                  << "Batch Size: " << batchSize << "\n"
                  << "Each sample has " << InferFlame_results.size() << " output variables\n";
        
        for (int i = 0; i < batchSize; i++) {
            std::cout << "\nSample #" << i + 1 << " Results:\n";
            
            for (size_t j = 0; j < batchResults[i].size(); j++) {
                size_t nameIndex = manager.numDimensions + j;
                std::string varName = (nameIndex < manager.variableNames.size()) ? 
                                    manager.variableNames[nameIndex] : "Output_" + std::to_string(j);
                
                std::cout << "  " << std::setw(15) << std::left 
                          << varName << ": "
                          << std::scientific << std::setprecision(6)
                          << batchResults[i][j];
                
                if (j < InferFlame_results.size() && batchResults[i][j] != InferFlame_results[j]) {
                    std::cout << " (DIFFERS from single sample: " 
                              << std::scientific << std::setprecision(6)
                              << InferFlame_results[j] << ")";
                }
                std::cout << "\n";
            }
        }
        
        std::cout << "\nBatch Results Comparison:\n";
        int differences = 0;
        for (int i = 0; i < batchSize; i++) {
            for (size_t j = 0; j < batchResults[i].size(); j++) {
                if (j < InferFlame_results.size() && batchResults[i][j] != InferFlame_results[j]) {
                    differences++;
                }
            }
        }
        
        if (differences == 0) {
            std::cout << "  All batch results match the single sample result.\n";
        } else {
            std::cout << "  Found " << differences << " differences between batch results and single sample result.\n";
        }

    } catch (const std::exception& e) {
        std::cerr << "\n[ERROR] Exception occurred: " << e.what() << "\n";
        std::cerr << "[ERROR] Program terminated with error.\n";
        return 1;
    }

    std::cout << "=== InferFlame Interpolation Program Finished Successfully ===\n";
    return 0;
}