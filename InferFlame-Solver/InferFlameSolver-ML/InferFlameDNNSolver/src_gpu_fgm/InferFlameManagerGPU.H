#pragma once
// #include "H5GroupReader.h"
#include "CudaNNInference.H"
#include <vector>
#include <string>
#include <memory>

class InferFlameManagerGPU
{
public:
    // InferFlameManagerGPU(const std::string& filePath);

    InferFlameManagerGPU(const std::string& filePath, const std::string& modelDir = "");
    
    std::vector<double> interpolateBatch(
        const std::vector<std::vector<double>>& controlVariablesBatch, 
        bool rangeMode
    );
    ~InferFlameManagerGPU();
    
    int getNumDimensions() const { return numDimensions; }
    int sourceVariableIndex = -1;
    int getNumVariables() const { return numVariables; }
    
    int numDimensions, numVariables, numInterpolationPoints;
    std::vector<int> gridSizes;
    std::vector<std::string> variableNames;
    std::vector<std::vector<double>> controlVariableGrid, minControlValues, maxControlValues;
    std::vector<double> gridData;
    std::vector<std::string> getVariableNames() const { return variableNames; }
    double* interpolateAndInferOnDevice(double* d_controlVariables, int batchSize, bool rangeMode);

private:
    
    std::unique_ptr<CudaNNInference> cudaNNInference;
    std::string modelRootDir;
    int* d_gridSizes;
    double** d_controlVariableGrid;
    double** d_minControlValues;
    double** d_maxControlValues;
    double* d_gridData;
};