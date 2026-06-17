#include "InferFlameManager.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <stdexcept>
#include <iomanip>
#include <fstream>

int main(int argc, char* argv[]) {
    // 参数格式：程序名 数据库路径 控制参数...
    // 示例：lookUp database.h5 0.2 0.5 0.3
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] 
                  << " <database_path> <control_var1> [control_var2...]\n"
                  << "Note: Number of control variables must match database dimensions!!!\n"
                  << "Example: " << argv[0] << " database.h5 0.5 0.3 0.2\n";
        return 1;
    }

    try {
        // 解析基础参数
        const std::string dbPath = argv[1];
        
        // 检查文件是否存在
        std::ifstream dbFile(dbPath.c_str());
        if (!dbFile.good()) {
            throw std::runtime_error("Database file does not exist: " + dbPath);
        }

        // 转换控制参数
        std::vector<double> controlVars;
        for (int i = 2; i < argc; ++i) {
            try {
                controlVars.push_back(std::stod(argv[i]));
            } catch (const std::exception&) {
                throw std::runtime_error("Invalid control variable #" + 
                    std::to_string(i-1) + ": '" + argv[i] + "'");
            }
        }

        // 初始化InferFlameManager（自动加载数据库）
        auto t1 = std::chrono::high_resolution_clock::now();
        InferFlameManager manager(dbPath);
        auto t2 = std::chrono::high_resolution_clock::now();
        
        // 维度校验
        if (controlVars.size() != static_cast<size_t>(manager.numDimensions)) {
            throw std::runtime_error(
                "Dimension mismatch! Database requires " + 
                std::to_string(manager.numDimensions) + 
                " control variables, but got " + 
                std::to_string(controlVars.size())
            );
        }

        // 执行插值
        auto t3 = std::chrono::high_resolution_clock::now();
        std::vector<double> results = manager.interpolate(controlVars);
        auto t4 = std::chrono::high_resolution_clock::now();

        // 计算时间
        auto init_time = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1);
        auto calc_time = std::chrono::duration_cast<std::chrono::microseconds>(t4 - t3);

        // 输出结果
        std::cout << "\n=== InferFlame Interpolation Results ===\n"
                  << "Database: " << dbPath << "\n"
                  << "Dimensions: " << manager.numDimensions << "\n"
                  << "Variables: " << manager.numVariables << "\n"
                  << "Input Parameters:\n";
        
        // 输出输入参数
        for (size_t i = 0; i < controlVars.size(); ++i) {
            std::cout << "  " << std::setw(15) << std::left 
                      << manager.variableNames[i] << ": " 
                      << std::fixed << std::setprecision(6)
                      << controlVars[i] << "\n";
        }

        // 输出结果参数
        std::cout << "\nOutput Results:\n";
        const size_t output_offset = manager.numDimensions;
        for (size_t i = 0; i < results.size(); ++i) {
            std::cout << "  " << std::setw(15) << std::left 
                      << manager.variableNames[output_offset + i] << ": "
                      << std::scientific << std::setprecision(6)
                      << results[i] << "\n";
        }

        std::cout << "\nPerformance:\n"
                  << "  Initialization: " << init_time.count() << " ms\n"
                  << "  Calculation:    " << calc_time.count() << " μs\n"
                  << "=================================\n";

    } catch (const std::exception& e) {
        std::cerr << "\n[Error] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
