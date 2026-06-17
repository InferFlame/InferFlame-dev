#pragma once
#include <vector>
#include <string>
#include <memory>
#include "InferFlameInference.h"

class InferFlameManagerNNCPU
{
public:
    InferFlameManagerNNCPU(const std::string& filePath, const std::string& modelDir);
    // ~InferFlameManagerNNCPU();
    
    std::vector<double> interpolate(std::vector<double>& controlVariables, bool rangeMode = false, int index = -1);
    
    std::vector<std::vector<double>> interpolateBatch(std::vector<std::vector<double>>& controlVariablesBatch, bool rangeMode = false, int index = -1);
    
    int sourceVariableIndex = -1;
    int getNumDimensions() const { return numDimensions; }
    
    int getNumVariables() const { return numVariables; }
    
    int numDimensions, numVariables, numInterpolationPoints;
    std::vector<int> gridSizes;
    std::vector<std::string> variableNames;
    std::vector<std::vector<double>> controlVariableGrid, minControlValues, maxControlValues;
    std::vector<double> gridData;

    std::unique_ptr<InferFlameInference> InferFlameInference;

private:
    std::vector<double> prepareNNInput(std::vector<double>& controlVariables, bool rangeMode, int index);

    double getPVScaled(std::vector<double>& controlVariables, bool rangeMode, int index);
    
    std::vector<double> processNNOutput(const std::vector<double>& nnInput);
};