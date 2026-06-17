#include "InferFlameManagerGPU.H"
#include <algorithm>
#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include <cmath>
#include <fstream>
#include <cstdint>
#include <stdexcept>
#include <chrono>
#include <thread>
#include <chrono>
#include <iomanip>

#define CHECK_CUDA_ERROR(call) \
do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d code=%d(%s) \"%s\"\n", \
            __FILE__, __LINE__, err, cudaGetErrorString(err), #call); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

__device__ int lower_bound_device(const double* array, int size, double value) {
    int left = 0;
    int right = size;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (array[mid] < value) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left;
}

__device__ double clamp_device(double value, double min, double max) {
    return value < min ? min : (value > max ? max : value);
}

__device__ double safeDivideDevice(double a, double b) {
    if (b == 0.0) return 0.0;
    return a / b;
}

__global__ void interpolateLastDimNormalizedKernel(
    double* controlVariablesBatch,
    const int* gridSizes,
    const double* const* controlVariableGrid,
    const double* const* minControlValues,
    const double* const* maxControlValues,
    int numDimensions,
    int numInterpolationPoints,
    int batchSize,
    double* results
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batchSize) return;
    
    double* controlVariables = &controlVariablesBatch[tid * numDimensions];
    
    double weights[32];
    int gridIndices[32];
    
    weights[0] = 1.0;
    for (int i = 1; i < numInterpolationPoints; ++i) {
        weights[i] = 0.0;
    }
    for (int i = 0; i < numInterpolationPoints; ++i) {
        gridIndices[i] = 0;
    }
    
    double lastDimNormalized = 0.0;
    
    for (int currentDim = 0; currentDim < numDimensions; ++currentDim) {
        const int stride = 1 << (numDimensions - currentDim - 1);
        const double* gridPoints = controlVariableGrid[currentDim];
        const double* dimensionMin = minControlValues[currentDim];
        const double* dimensionMax = maxControlValues[currentDim];
        
        double currentLevelMin = 0.0, currentLevelMax = 0.0;
        for (int i = 0; i < numInterpolationPoints; i += stride << 1) {
            currentLevelMin += weights[i] * dimensionMin[gridIndices[i]];
            currentLevelMax += weights[i] * dimensionMax[gridIndices[i]];
        }

        double range = currentLevelMax - currentLevelMin;
        double normalized = clamp_device(safeDivideDevice(controlVariables[currentDim] - currentLevelMin, range), 0.0, 1.0);
        
        if (currentDim == numDimensions - 1) {
            lastDimNormalized = normalized;
            break;
        }
        
        controlVariables[currentDim] = normalized * range + currentLevelMin;
        
        int pos = lower_bound_device(gridPoints, gridSizes[currentDim], normalized);
        int leftIdx = max(0, min(pos - 1, gridSizes[currentDim] - 2));
        
        double weightRight = safeDivideDevice(normalized - gridPoints[leftIdx], gridPoints[leftIdx + 1] - gridPoints[leftIdx]);
        
        for (int i = 0; i < numInterpolationPoints; i += stride << 1) {
            int pairedIndex = i + stride;
            weights[pairedIndex] = weights[i] * weightRight;
            weights[i] *= (1.0 - weightRight);
            gridIndices[pairedIndex] = gridIndices[i] * gridSizes[currentDim] + leftIdx + 1;
            gridIndices[i] = gridIndices[i] * gridSizes[currentDim] + leftIdx;
        }
    }
    
    results[tid] = lastDimNormalized;
}

__global__ void interpolateBatchKernel(
    double* controlVariablesBatch,
    const int* gridSizes,
    const double* const* controlVariableGrid,
    const double* const* minControlValues,
    const double* const* maxControlValues,
    int numDimensions,
    int numInterpolationPoints,
    int batchSize,
    bool rangeMode,
    double* results
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batchSize) return;
    
    double* controlVariables = &controlVariablesBatch[tid * numDimensions];
    
    double weights[32];
    int gridIndices[32];
    
    weights[0] = 1.0;
    for (int i = 1; i < numInterpolationPoints; ++i) {
        weights[i] = 0.0;
    }
    for (int i = 0; i < numInterpolationPoints; ++i) {
        gridIndices[i] = 0;
    }
    
    for (int currentDim = 0; currentDim < numDimensions; ++currentDim) {
        const int stride = 1 << (numDimensions - currentDim - 1);
        const double* gridPoints = controlVariableGrid[currentDim];
        const double* dimensionMin = minControlValues[currentDim];
        const double* dimensionMax = maxControlValues[currentDim];
        
        double currentLevelMin = 0.0, currentLevelMax = 0.0;
        for (int i = 0; i < numInterpolationPoints; i += stride << 1) {
            currentLevelMin += weights[i] * dimensionMin[gridIndices[i]];
            currentLevelMax += weights[i] * dimensionMax[gridIndices[i]];
        }

        if (rangeMode && currentDim == numDimensions - 1) {
            results[tid * 2] = currentLevelMin;
            results[tid * 2 + 1] = currentLevelMax;
            return;
        }
        
        double range = currentLevelMax - currentLevelMin;
        double normalized = clamp_device(safeDivideDevice(controlVariables[currentDim] - currentLevelMin, range), 0.0, 1.0);
        
        controlVariables[currentDim] = normalized * range + currentLevelMin;
        
        int pos = lower_bound_device(gridPoints, gridSizes[currentDim], normalized);
        int leftIdx = max(0, min(pos - 1, gridSizes[currentDim] - 2));
        
        double weightRight = safeDivideDevice(normalized - gridPoints[leftIdx], gridPoints[leftIdx + 1] - gridPoints[leftIdx]);
        
        for (int i = 0; i < numInterpolationPoints; i += stride << 1) {
            int pairedIndex = i + stride;
            weights[pairedIndex] = weights[i] * weightRight;
            weights[i] *= (1.0 - weightRight);
            gridIndices[pairedIndex] = gridIndices[i] * gridSizes[currentDim] + leftIdx + 1;
            gridIndices[i] = gridIndices[i] * gridSizes[currentDim] + leftIdx;
        }
        
        if (currentDim == numDimensions - 1) {
            for (int dim = 0; dim < numDimensions; ++dim) {
                results[tid * numDimensions + dim] = controlVariables[dim];
            }
        }
    }
}

__global__ void decorateSourceVariableKernel(
    double* nn_results,
    const double* last_dim_norm,
    int numVariables,
    int sourceVariableIndex,
    int batchSize
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batchSize) return;
    
    double* source_var_ptr = &nn_results[tid * numVariables + sourceVariableIndex];
    
    if (*source_var_ptr < 0) {
        *source_var_ptr = 0.0;
    }
    
    if (last_dim_norm[tid] > 0.97 || last_dim_norm[tid] < 0.03) {
        *source_var_ptr = 0.0;
    }
}

double* InferFlameManagerGPU::interpolateAndInferOnDevice(
    double* d_controlVariables,
    int batchSize,
    bool rangeMode
) {
    auto gpuTotalStart = std::chrono::high_resolution_clock::now();
    
    int resultSize = rangeMode ? 2 : numDimensions;
    
    double* d_results;
    CHECK_CUDA_ERROR(cudaMalloc(&d_results, batchSize * resultSize * sizeof(double)));
    
    int blockSize = 256;
    int gridSize = (batchSize + blockSize - 1) / blockSize;
    
    auto interpolationStart = std::chrono::high_resolution_clock::now();
    
    interpolateBatchKernel<<<gridSize, blockSize>>>(
        d_controlVariables,
        d_gridSizes,
        (const double* const*)d_controlVariableGrid,
        (const double* const*)d_minControlValues,
        (const double* const*)d_maxControlValues,
        numDimensions,
        numInterpolationPoints,
        batchSize,
        rangeMode,
        d_results
    );
    
    CHECK_CUDA_ERROR(cudaGetLastError());
    
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    
    auto interpolationEnd = std::chrono::high_resolution_clock::now();
    
    bool hasNNInference = (cudaNNInference != nullptr);
    if (rangeMode || !hasNNInference) {
        auto gpuTotalEnd = std::chrono::high_resolution_clock::now();
        auto interpolationDuration = std::chrono::duration_cast<std::chrono::microseconds>(interpolationEnd - interpolationStart);
        auto gpuTotalDuration = std::chrono::duration_cast<std::chrono::microseconds>(gpuTotalEnd - gpuTotalStart);
        
        std::cout << "  GPU - interpolation: " << interpolationDuration.count() << " us" << std::endl;
        std::cout << "  GPU - GPU: " << gpuTotalDuration.count() << " us" << std::endl;
        
        return d_results;
    }
    
    auto nnInferenceStart = std::chrono::high_resolution_clock::now();
    
    torch::Tensor interpolated_tensor = torch::from_blob(d_results, 
        {batchSize, numDimensions}, 
        torch::dtype(torch::kFloat64).device(torch::kCUDA));
    
    torch::Tensor nn_result_tensor = cudaNNInference->predictBatch(interpolated_tensor, batchSize);
    
    double* d_nn_results = nn_result_tensor.data_ptr<double>();
    
    auto nnInferenceEnd = std::chrono::high_resolution_clock::now();
    
    CHECK_CUDA_ERROR(cudaFree(d_results));
    
    auto postProcessStart = std::chrono::high_resolution_clock::now();
    
    double* d_last_dim_norm;
    CHECK_CUDA_ERROR(cudaMalloc(&d_last_dim_norm, batchSize * sizeof(double)));
    
    blockSize = 256;
    gridSize = (batchSize + blockSize - 1) / blockSize;
    
    interpolateLastDimNormalizedKernel<<<gridSize, blockSize>>>(
        d_controlVariables,
        d_gridSizes,
        (const double* const*)d_controlVariableGrid,
        (const double* const*)d_minControlValues,
        (const double* const*)d_maxControlValues,
        numDimensions,
        numInterpolationPoints,
        batchSize,
        d_last_dim_norm
    );
    
    CHECK_CUDA_ERROR(cudaGetLastError());
    
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    
    int sourceVarIndexInAll = sourceVariableIndex;
    
    decorateSourceVariableKernel<<<gridSize, blockSize>>>(
        d_nn_results,
        d_last_dim_norm,
        numVariables,
        sourceVarIndexInAll,
        batchSize
    );
    
    CHECK_CUDA_ERROR(cudaGetLastError());
    
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    
    CHECK_CUDA_ERROR(cudaFree(d_last_dim_norm));
    
    auto postProcessEnd = std::chrono::high_resolution_clock::now();
    auto gpuTotalEnd = std::chrono::high_resolution_clock::now();
    
    auto interpolationDuration = std::chrono::duration_cast<std::chrono::microseconds>(interpolationEnd - interpolationStart);
    auto nnInferenceDuration = std::chrono::duration_cast<std::chrono::microseconds>(nnInferenceEnd - nnInferenceStart);
    auto postProcessDuration = std::chrono::duration_cast<std::chrono::microseconds>(postProcessEnd - postProcessStart);
    auto gpuTotalDuration = std::chrono::duration_cast<std::chrono::microseconds>(gpuTotalEnd - gpuTotalStart);
    
    std::cout << "  GPU internal timing detail:" << std::endl;
    std::cout << "    - Interpolation: " << interpolationDuration.count() << " us" << std::endl;
    std::cout << "    - Neural network inference: " << nnInferenceDuration.count() << " us" << std::endl;
    std::cout << "    - Post-processing: " << postProcessDuration.count() << " us" << std::endl;
    std::cout << "    - GPU total time: " << gpuTotalDuration.count() << " us" << std::endl;
    
    return d_nn_results;
    return  nullptr;
}

std::vector<double> InferFlameManagerGPU::interpolateBatch(
    const std::vector<std::vector<double>>& controlVariablesBatch, 
    bool rangeMode
) {
    return {};
}

InferFlameManagerGPU::InferFlameManagerGPU(const std::string& filePath, const std::string& modelDir) 
    : modelRootDir(modelDir) {
    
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
    
    numVariables = variableNames.size() - gridSizes.size();
    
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
    
    CHECK_CUDA_ERROR(cudaMalloc(&d_gridSizes, numDimensions * sizeof(int)));
    CHECK_CUDA_ERROR(cudaMemcpy(d_gridSizes, gridSizes.data(), numDimensions * sizeof(int), cudaMemcpyHostToDevice));
    
    CHECK_CUDA_ERROR(cudaMalloc(&d_controlVariableGrid, numDimensions * sizeof(double*)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_minControlValues, numDimensions * sizeof(double*)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_maxControlValues, numDimensions * sizeof(double*)));
    
    std::vector<double*> hostControlGridPtrs(numDimensions);
    std::vector<double*> hostMinValuesPtrs(numDimensions);
    std::vector<double*> hostMaxValuesPtrs(numDimensions);
    
    for (int dim = 0; dim < numDimensions; ++dim) {
        double* d_grid;
        size_t gridSize = controlVariableGrid[dim].size();
        CHECK_CUDA_ERROR(cudaMalloc(&d_grid, gridSize * sizeof(double)));
        CHECK_CUDA_ERROR(cudaMemcpy(d_grid, controlVariableGrid[dim].data(), 
                                gridSize * sizeof(double), cudaMemcpyHostToDevice));
        hostControlGridPtrs[dim] = d_grid;
        
        double* d_min;
        size_t minSize = minControlValues[dim].size();
        CHECK_CUDA_ERROR(cudaMalloc(&d_min, minSize * sizeof(double)));
        CHECK_CUDA_ERROR(cudaMemcpy(d_min, minControlValues[dim].data(), 
                                minSize * sizeof(double), cudaMemcpyHostToDevice));
        hostMinValuesPtrs[dim] = d_min;
        
        double* d_max;
        size_t maxSize = maxControlValues[dim].size();
        CHECK_CUDA_ERROR(cudaMalloc(&d_max, maxSize * sizeof(double)));
        CHECK_CUDA_ERROR(cudaMemcpy(d_max, maxControlValues[dim].data(), 
                                maxSize * sizeof(double), cudaMemcpyHostToDevice));
        hostMaxValuesPtrs[dim] = d_max;
    }
    
    CHECK_CUDA_ERROR(cudaMemcpy(d_controlVariableGrid, hostControlGridPtrs.data(), 
                               numDimensions * sizeof(double*), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_minControlValues, hostMinValuesPtrs.data(), 
                               numDimensions * sizeof(double*), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_maxControlValues, hostMaxValuesPtrs.data(), 
                               numDimensions * sizeof(double*), cudaMemcpyHostToDevice));
                        
    for (int i = 0; i < variableNames.size(); ++i) {
        if (variableNames[i].find("SOURCE_CV") != std::string::npos) {
            sourceVariableIndex = i - numDimensions;
            std::cout << "SOURCE_CV address: " << sourceVariableIndex <<std::endl;
            break;
        }
    }
    
    if (!modelDir.empty()) {
        try {
            cudaNNInference = std::make_unique<CudaNNInference>(modelDir, numDimensions, numVariables);
        } catch (const std::exception& e) {
            std::cerr << "Warning: CUDA neural network inference: " << e.what() << std::endl;
            std::cerr << "Continuing without neural-network acceleration" << std::endl;
        }
    }
}

InferFlameManagerGPU::~InferFlameManagerGPU() {
    cudaFree(d_gridSizes);
    
    std::vector<double*> hostControlGridPtrs(numDimensions);
    std::vector<double*> hostMinValuesPtrs(numDimensions);
    std::vector<double*> hostMaxValuesPtrs(numDimensions);
    
    cudaMemcpy(hostControlGridPtrs.data(), d_controlVariableGrid, 
               numDimensions * sizeof(double*), cudaMemcpyDeviceToHost);
    cudaMemcpy(hostMinValuesPtrs.data(), d_minControlValues, 
               numDimensions * sizeof(double*), cudaMemcpyDeviceToHost);
    cudaMemcpy(hostMaxValuesPtrs.data(), d_maxControlValues, 
               numDimensions * sizeof(double*), cudaMemcpyDeviceToHost);
    
    for (int dim = 0; dim < numDimensions; ++dim) {
        cudaFree(hostControlGridPtrs[dim]);
        cudaFree(hostMinValuesPtrs[dim]);
        cudaFree(hostMaxValuesPtrs[dim]);
    }
    
    cudaFree(d_controlVariableGrid);
    cudaFree(d_minControlValues);
    cudaFree(d_maxControlValues);
}