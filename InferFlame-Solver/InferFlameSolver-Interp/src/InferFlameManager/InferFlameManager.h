#pragma once
// #include "H5GroupReader.h"
#include <vector>
#include <string>

class InferFlameManager
{
public:

    std::vector<double> interpolate(std::vector<double>& controlVariables, bool rangeMode = false, int index = -1);
    InferFlameManager(const std::string& filePath);
    int numDimensions, numVariables, numInterpolationPoints;
    std::vector<int> gridSizes;
    std::vector<std::string> variableNames;
    std::vector<std::vector<double>> controlVariableGrid, minControlValues, maxControlValues;
    std::vector<double> gridData;
};