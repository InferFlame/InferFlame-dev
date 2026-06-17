#include "InferFlameManagerNNCPU.h"
#include "InferFlameInference.h"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <cctype>
#include <iomanip>

inline double safeDivide(double numerator, double denominator, double defaultValue = 0.0) {
    return std::abs(denominator) < 1e-9 ? defaultValue : numerator / denominator;
}

std::vector<double> InferFlameManagerNNCPU::prepareNNInput(std::vector<double>& controlVariables, bool rangeMode, int index) {
    std::vector<double> weights(numInterpolationPoints);
    weights[0] = 1.0;
    std::vector<int> gridIndices(numInterpolationPoints);

    for (int currentDim = 0; currentDim < numDimensions; ++currentDim) {
        const int stride = 1 << (numDimensions - currentDim - 1);
        const auto& gridPoints = controlVariableGrid[currentDim];
        const auto& dimensionMin = minControlValues[currentDim];
        const auto& dimensionMax = maxControlValues[currentDim];

        double currentLevelMin = 0.0, currentLevelMax = 0.0;
        for (int i = 0; i < numInterpolationPoints; i += stride << 1) {
            currentLevelMin += weights[i] * dimensionMin[gridIndices[i]];
            currentLevelMax += weights[i] * dimensionMax[gridIndices[i]];
        }

        if (rangeMode && currentDim == controlVariables.size())
            return {currentLevelMin, currentLevelMax};

        double range = currentLevelMax - currentLevelMin;
        double normalized = std::clamp(safeDivide(controlVariables[currentDim] - currentLevelMin, range), 0.0, 1.0);
        controlVariables[currentDim] = normalized * range + currentLevelMin;

        auto it = std::lower_bound(gridPoints.begin(), gridPoints.end(), normalized);
        size_t leftIdx = std::clamp(std::distance(gridPoints.begin(), it) - 1, ptrdiff_t(0), static_cast<ptrdiff_t>(gridPoints.size() - 2));
        double weightRight = safeDivide(normalized - gridPoints[leftIdx], gridPoints[leftIdx + 1] - gridPoints[leftIdx]);

        for (int i = 0; i < numInterpolationPoints; i += stride << 1) {
            int pairedIndex = i + stride;
            weights[pairedIndex] = weights[i] * weightRight;
            weights[i] *= 1. - weightRight;
            gridIndices[pairedIndex] = gridIndices[i] * gridSizes[currentDim] + leftIdx + 1;
            gridIndices[i] = gridIndices[i] * gridSizes[currentDim] + leftIdx;
        }

        if (currentDim == numDimensions - 1) {
            return controlVariables;
        }
    }
    return {};
}

double InferFlameManagerNNCPU::getPVScaled(std::vector<double>& controlVariables, bool rangeMode, int index) {
    std::vector<double> weights(numInterpolationPoints);
    weights[0] = 1.0;
    std::vector<int> gridIndices(numInterpolationPoints);

    for (int currentDim = 0; currentDim < numDimensions; ++currentDim) {
        const int stride = 1 << (numDimensions - currentDim - 1);
        const auto& gridPoints = controlVariableGrid[currentDim];
        const auto& dimensionMin = minControlValues[currentDim];
        const auto& dimensionMax = maxControlValues[currentDim];

        double currentLevelMin = 0.0, currentLevelMax = 0.0;
        for (int i = 0; i < numInterpolationPoints; i += stride << 1) {
            currentLevelMin += weights[i] * dimensionMin[gridIndices[i]];
            currentLevelMax += weights[i] * dimensionMax[gridIndices[i]];
        }

        double range = currentLevelMax - currentLevelMin;
        double normalized = std::clamp(safeDivide(controlVariables[currentDim] - currentLevelMin, range), 0.0, 1.0);
        controlVariables[currentDim] = normalized * range + currentLevelMin;

        auto it = std::lower_bound(gridPoints.begin(), gridPoints.end(), normalized);
        size_t leftIdx = std::clamp(std::distance(gridPoints.begin(), it) - 1, ptrdiff_t(0), static_cast<ptrdiff_t>(gridPoints.size() - 2));
        double weightRight = safeDivide(normalized - gridPoints[leftIdx], gridPoints[leftIdx + 1] - gridPoints[leftIdx]);

        for (int i = 0; i < numInterpolationPoints; i += stride << 1) {
            int pairedIndex = i + stride;
            weights[pairedIndex] = weights[i] * weightRight;
            weights[i] *= 1. - weightRight;
            gridIndices[pairedIndex] = gridIndices[i] * gridSizes[currentDim] + leftIdx + 1;
            gridIndices[i] = gridIndices[i] * gridSizes[currentDim] + leftIdx;
        }

        if (currentDim == numDimensions - 1) {
            return normalized;
        }
    }
    return 0.;
}

std::vector<double> InferFlameManagerNNCPU::processNNOutput(const std::vector<double>& nnInput) {
    if (!InferFlameInference) {
        throw std::runtime_error("neural network inference");
    }
    
    std::vector<float> nnInputFloat(nnInput.begin(), nnInput.end());
    
    std::vector<float> nnOutput = InferFlameInference->predict(nnInputFloat);
    
    std::vector<double> finalResults(nnOutput.begin(), nnOutput.end());
    
    return finalResults;
}

std::vector<double> InferFlameManagerNNCPU::interpolate(std::vector<double>& controlVariables, bool rangeMode, int index) {

    std::vector<double> nnInput = prepareNNInput(controlVariables, rangeMode, index);
    double PVScaled = getPVScaled(controlVariables, rangeMode, index);
    if (rangeMode && nnInput.size() == 2) {
        return nnInput;
    }
    
    auto result = processNNOutput(nnInput);
    result[sourceVariableIndex] = std::max(((PVScaled > 0.97 || PVScaled < 0.03) ? 0. :result[sourceVariableIndex]), 0.);
    return result;
}

std::vector<std::vector<double>> InferFlameManagerNNCPU::interpolateBatch(std::vector<std::vector<double>>& controlVariablesBatch, bool rangeMode, int index) {
    if (controlVariablesBatch.empty()) {
        return {};
    }

    std::vector<std::vector<double>> results;
    results.reserve(controlVariablesBatch.size());

    if (rangeMode) {
        for (auto& controlVariables : controlVariablesBatch) {
            results.push_back(prepareNNInput(controlVariables, rangeMode, index));
        }
        return results;
    }

    std::vector<std::vector<double>> nnInputsBatch;
    std::vector<double> pvScaledValues;
    nnInputsBatch.reserve(controlVariablesBatch.size());
    pvScaledValues.reserve(controlVariablesBatch.size());

    for (auto& controlVariables : controlVariablesBatch) {
        nnInputsBatch.push_back(prepareNNInput(controlVariables, rangeMode, index));
        pvScaledValues.push_back(getPVScaled(controlVariables, rangeMode, index));
    }

    std::vector<std::vector<double>> nnOutputsBatch;
    if (InferFlameInference) {
        std::vector<std::vector<float>> floatInputs;
        floatInputs.reserve(nnInputsBatch.size());
        for (const auto& input : nnInputsBatch) {
            floatInputs.emplace_back(input.begin(), input.end());
        }

        auto floatOutputs = InferFlameInference->predictBatch(floatInputs);

        nnOutputsBatch.reserve(floatOutputs.size());
        for (const auto& output : floatOutputs) {
            nnOutputsBatch.emplace_back(output.begin(), output.end());
        }
    } else {
        throw std::runtime_error("neural network inference");
    }

    for (size_t i = 0; i < nnOutputsBatch.size(); ++i) {
        auto& result = nnOutputsBatch[i];
        double pvScaled = pvScaledValues[i];
        
        if (pvScaled > 0.97 || pvScaled < 0.03) {
            result[sourceVariableIndex] = 0.0;
        } else {
            result[sourceVariableIndex] = std::max(result[sourceVariableIndex], 0.0);
        }
        results.push_back(std::move(result));
    }

    return results;
}

InferFlameManagerNNCPU::InferFlameManagerNNCPU(const std::string& filePath, const std::string& modelDir) {
    std::ifstream file(filePath);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + filePath);
    }
    
    std::string line;
    std::string currentSection;
    
    std::getline(file, line);
    
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        
        if (line[0] == '#') {
            if (line.find("Grid dimensions") != std::string::npos) {
                break;
            }
            continue;
        }
        
        if (!line.empty() && line.back() == '\n') {
            line.pop_back();
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        
        variableNames.push_back(line);
    }
    
    numVariables = variableNames.size();
    
    std::getline(file, line);
    
    std::istringstream dimStream(line);
    int dim;
    while (dimStream >> dim) {
        gridSizes.push_back(dim);
    }
    numDimensions = gridSizes.size();
    std::getline(file, line);
    std::getline(file, line);
    
    std::getline(file, line);
    size_t pos = line.find_last_of(' ');
    if (pos != std::string::npos) {
        uint32_t cv_size = std::stoi(line.substr(pos + 1));
        
        if (cv_size != numDimensions) {
            std::cerr << "Warning: variables(" << cv_size 
                      << ")dimension(" << numDimensions << ")mismatch" << std::endl;
        }
    }
    
    controlVariableGrid.resize(numDimensions);
    minControlValues.resize(numDimensions);
    maxControlValues.resize(numDimensions);
    
    for (int dim = 0; dim < numDimensions; ++dim) {
        std::getline(file, line);
        
        std::getline(file, line);
        std::getline(file, line);
        
        std::istringstream gridStream(line);
        double value;
        while (gridStream >> value) {
            controlVariableGrid[dim].push_back(value);
        }
        
        std::getline(file, line);
        std::getline(file, line);
        
        std::istringstream minStream(line);
        while (minStream >> value) {
            minControlValues[dim].push_back(value);
        }
        
        std::getline(file, line);
        std::getline(file, line);
        
        std::istringstream maxStream(line);
        while (maxStream >> value) {
            maxControlValues[dim].push_back(value);
        }
    }
    
    file.close();
    
    numInterpolationPoints = 1 << numDimensions;

    for (int i = 0; i < variableNames.size(); ++i) {
        // std::string lowerName = variableNames[i];
        
        if (variableNames[i].find("SOURCE_CV") != std::string::npos) {
            sourceVariableIndex = i - numDimensions;
            std::cout << "SOURCE_CV address: " << sourceVariableIndex <<std::endl;
            break;
        }
    }
    
    if (!modelDir.empty()) {
        try {
            InferFlameInference = std::make_unique<InferFlameInference>(modelDir);
            std::cout << "neural network inference" << std::endl;
            
            int nnInputDim = InferFlameInference->get_input_dim();
            if (nnInputDim != numDimensions) {
                std::cerr << "Warning: dimension(" << nnInputDim 
                          << ") does not match control variable dimension count (" << numDimensions << ")" << std::endl;
            }
            
            const auto& indices = InferFlameInference->get_indices();
            if (!indices.empty()) {
                std::cout << "indices,indices: " << indices.size() << std::endl;
            }
            
            InferFlameInference->print_model_info();
            
        } catch (const std::exception& e) {
            std::cerr << "Warning: neural network inference: " << e.what() << std::endl;
            std::cerr << "Continuing without neural-network acceleration" << std::endl;
            InferFlameInference.reset();
        }
    }
}
