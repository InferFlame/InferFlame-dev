#include "InferFlameManager.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <stdexcept>
#include <iomanip>
#include <fstream>

int main(int argc, char* argv[]) {
    // 参数格式：程序名 数据库路径 控制参数... 索引 温度值
    // 示例：lookUp database.h5 0.2 0.5 1 300.0
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] 
                  << " <database_path> <control_var1> [control_var2...] <index> <temperature>\n"
                  << "Note: Last 2 parameters (index and temperature) will be read but not used in interpolation\n"
                  << "Example: " << argv[0] << " database.h5 0.5 0.3 1 300.0\n";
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

        // 解析所有参数（包括最后两个）
        std::vector<double> allParams;
        for (int i = 2; i < argc; ++i) {
            try {
                allParams.push_back(std::stod(argv[i]));
            } catch (const std::exception&) {
                throw std::runtime_error("Invalid parameter #" + 
                    std::to_string(i-1) + ": '" + argv[i] + "'");
            }
        }

        // 分离控制变量和最后两个参数
        size_t numControlVars = allParams.size() - 2;
        std::vector<double> controlVars(allParams.begin(), allParams.begin() + numControlVars);
        double index = allParams[allParams.size()-2];
        double temperature = allParams.back();

        // 初始化InferFlameManager
        auto t1 = std::chrono::high_resolution_clock::now();
        InferFlameManager manager(dbPath);
        auto t2 = std::chrono::high_resolution_clock::now();
        
        // 维度校验（仅使用控制变量）
        if (controlVars.size() + 1 != static_cast<size_t>(manager.numDimensions)) {
            throw std::runtime_error(
                "Dimension mismatch! Database requires " + 
                std::to_string(manager.numDimensions) + 
                " control variables (excluding last 2 parameters), but got " + 
                std::to_string(controlVars.size())
            );
        }

        // 执行插值（仅使用控制变量）
        auto t3 = std::chrono::high_resolution_clock::now();
        int indexOfT = - 1;
        auto& variableNames = manager.variableNames;
        for (int i = 0; i < variableNames.size(); i++)
            if (variableNames[i] == "T")
                indexOfT = i;
        std::vector<double> prefixCV(controlVars.begin(), controlVars.begin() + index);
        auto CVLookUp = controlVars;
        CVLookUp.insert(CVLookUp.begin() + index, 0.);
        auto enthalpyRange = manager.interpolate(prefixCV, true);
        double leftEnthalpy = enthalpyRange[0], rightEnthalpy = enthalpyRange[1];
        int maxInteration = 30;
        while (maxInteration--){
            double midEnthalpy = 0.5 * (leftEnthalpy + rightEnthalpy);
            auto prefixCVWithH = prefixCV;
            prefixCVWithH.push_back(midEnthalpy);
            auto CVTemp = CVLookUp;
            CVTemp[index] = midEnthalpy;
            auto TLookUp = manager.interpolate(CVTemp, false, indexOfT - manager.numDimensions)[0];
            std::cout<<"Interation: " << maxInteration << " ";
            std::cout<<"updated T:" << TLookUp << std::endl;
            
            if (TLookUp < temperature)
                leftEnthalpy = midEnthalpy;
            else
                rightEnthalpy = midEnthalpy;
            if (std::abs(leftEnthalpy - rightEnthalpy) < 1e-4)
                break;
        }

        auto t4 = std::chrono::high_resolution_clock::now();

        // 计算时间
        auto init_time = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1);
        auto calc_time = std::chrono::duration_cast<std::chrono::microseconds>(t4 - t3);

        // 输出结果
        std::cout << "\n=== InferFlame Interpolation Results ===\n"
                  << "Database: " << dbPath << "\n"
                  << "Dimensions: " << manager.numDimensions << "\n"
                  << "Variables: " << manager.numVariables << "\n"
                  << "Additional Parameters (not used in interpolation):\n"
                  << "  Index: " << static_cast<int>(index) << "\n"
                  << "  Temperature: " << std::fixed << std::setprecision(2) << temperature << " K\n"
                  << "Input Parameters (used in interpolation):\n";

        std::cout << "Enthalpy range: " << enthalpyRange[0] << " to: " << enthalpyRange[1] << std::endl;
        std::cout << "Enthalpy retrived: " << leftEnthalpy << std::endl;
        
        // // 输出控制变量
        // for (size_t i = 0; i < controlVars.size(); ++i) {
        //     std::cout << "  " << std::setw(15) << std::left 
        //               << manager.variableNames[i] << ": " 
        //               << std::fixed << std::setprecision(6)
        //               << controlVars[i] << "\n";
        // }

        // // 输出结果参数
        // std::cout << "\nOutput Results:\n";
        // const size_t output_offset = manager.numDimensions;
        // for (size_t i = 0; i < results.size(); ++i) {
        //     std::cout << "  " << std::setw(15) << std::left 
        //               << manager.variableNames[output_offset + i] << ": "
        //               << std::scientific << std::setprecision(6)
        //               << results[i] << "\n";
        // }

        // std::cout << "\nPerformance:\n"
        //           << "  Initialization: " << init_time.count() << " ms\n"
        //           << "  Calculation:    " << calc_time.count() << " μs\n"
        //           << "=================================\n";

    } catch (const std::exception& e) {
        std::cerr << "\n[Error] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
