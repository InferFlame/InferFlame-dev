// InferFlameManager.cpp
#include "InferFlameManager.h"
#include <algorithm>
#include "BinaryReader.h"
#include <fstream>
#include <stdexcept>
#include <iostream>

inline double safeDivide(double numerator, double denominator, double defaultValue = 0.0) {
    return std::abs(denominator) < 1e-8 ? defaultValue : numerator / denominator;
}

std::vector<double> InferFlameManager::interpolate(std::vector<double>& controlVariables, bool rangeMode, int index) {
    std::vector<double> interpolatedResults(numVariables);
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
            for (int point = 0; point < numInterpolationPoints; ++point) {
                int dataOffset = gridIndices[point] * numVariables;

                if (index != -1)
                    interpolatedResults[0] += weights[point] * gridData[dataOffset + index];
                else
                    for (int var = 0; var < numVariables; ++var) 
                        interpolatedResults[var] += weights[point] * gridData[dataOffset + var];
                
            }
            return interpolatedResults;
        }
    }
    return {};
}

InferFlameManager::InferFlameManager(const std::string& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Error: Cannot open file: " + filePath);
    }

    std::cout << "========== InferFlameManager initialization complete ==========" << std::endl;
    std::cout << "File path: " << filePath << std::endl;

    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();
    file.seekg(0, std::ios::beg);
    std::cout << "File size: " << fileSize << " bytes" << std::endl;

    try {
        numDimensions = BinaryReader::readInt32BE(file);
        std::cout << "control variable dimension count: " << numDimensions << std::endl;
        
        gridSizes.resize(numDimensions);
        std::cout << "Grid dimensions: ";
        for (int i = 0; i < numDimensions; ++i) {
            gridSizes[i] = BinaryReader::readInt32BE(file);
            std::cout << gridSizes[i];
            if (i < numDimensions - 1) std::cout << " x ";
        }
        std::cout << std::endl;
        
        variableNames = BinaryReader::readArray<std::string>(file);
        numVariables = variableNames.size() - numDimensions;
        std::cout << "variables: " << variableNames.size() << std::endl;
        std::cout << "variables: " << numVariables << std::endl;
        
        std::cout << "\nReading data for each dimension:" << std::endl;
        for (int dim = 0; dim < numDimensions; ++dim) {
            std::cout << "  Dimension " << dim << ":" << std::endl;
            
            std::cout << "    Reading grid-point array..." << std::endl;
            std::vector<double> gridPoints = BinaryReader::readArray<double>(file);
            controlVariableGrid.emplace_back(gridPoints);
            std::cout << "    Grid point count: " << gridPoints.size() << std::endl;
            
            if (gridPoints.size() >= 2) {
                std::cout << "    First two grid points: " << gridPoints[0] << ", " << gridPoints[1] << std::endl;
            }
            
            std::cout << "    min values..." << std::endl;
            std::vector<double> minValues = BinaryReader::readArray<double>(file);
            minControlValues.emplace_back(minValues);
            std::cout << "    Min-value array size: " << minValues.size() << std::endl;
            
            std::cout << "    max values..." << std::endl;
            std::vector<double> maxValues = BinaryReader::readArray<double>(file);
            maxControlValues.emplace_back(maxValues);
            std::cout << "    Max-value array size: " << maxValues.size() << std::endl;
        }
        
        std::cout << "\nReading interpolation data..." << std::endl;
        gridData = BinaryReader::readArray<double>(file);
        numInterpolationPoints = 1 << numDimensions;
        
        std::cout << "Interpolation data count: " << gridData.size() << " floating-point values" << std::endl;
        
        size_t currentPos = file.tellg();
        std::cout << "\nbytes: " << currentPos << std::endl;
        std::cout << "bytes: " << (fileSize - currentPos) << std::endl;
        
        if (currentPos != fileSize) {
            std::cout << "Warning: File was not fully read" << std::endl;
        } else {
            std::cout << "File fully read" << std::endl;
        }
        
        std::cout << "========== InferFlameManager initialization complete ==========" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: Failed to read binary file: " << e.what() << std::endl;
        throw std::runtime_error("Error: Failed to read binary file: " + std::string(e.what()));
    }
}