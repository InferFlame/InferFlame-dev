#include "InferFlameWrapper.H"
#include <iostream>
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <chrono>

#define CHECK_CUDA_ERROR(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                  << cudaGetErrorString(err) << std::endl; \
        throw std::runtime_error("CUDA error"); \
    } \
}

extern void __global__ correct_internal_boundary_field_scalar(int num, int offset,
        const double *vf_internal, const int *face2Cells, double *vf_boundary);

__global__ void assembleControlVariablesKernel(
    const double* d_internal_CV0,
    const double* d_internal_CV1,
    const double* d_internal_CV2,
    const double* d_boundary_CV0,
    const double* d_boundary_CV1,
    const double* d_boundary_CV2,
    double* d_controlVariables,
    int internalBatchSize,
    int boundaryBatchSize
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = internalBatchSize + boundaryBatchSize;
    
    if (idx < totalSize) {
        int offset = idx * 3;
        if (idx < internalBatchSize) {
            d_controlVariables[offset + 0] = d_internal_CV0[idx];
            d_controlVariables[offset + 1] = d_internal_CV1[idx];
            d_controlVariables[offset + 2] = d_internal_CV2[idx];
        } else {
            int boundaryIdx = idx - internalBatchSize;
            d_controlVariables[offset + 0] = d_boundary_CV0[boundaryIdx];
            d_controlVariables[offset + 1] = d_boundary_CV1[boundaryIdx];
            d_controlVariables[offset + 2] = d_boundary_CV2[boundaryIdx];
        }
    }
}

__global__ void transposeForDistributionKernel(
    const double* d_input,
    double* d_output,
    int numVars,
    int totalBatchSize
) {
    int pointIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int varIdx = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (pointIdx < totalBatchSize && varIdx < numVars) {
        d_output[varIdx * totalBatchSize + pointIdx] = d_input[pointIdx * numVars + varIdx];
    }
}

__global__ void calculateAllMinMaxKernel(
    const double* d_results,
    double* d_min_values,
    double* d_max_values,
    int numVars,
    int totalBatchSize
) {
    extern __shared__ double shared_mem[];
    
    int varIdx = blockIdx.x;
    int tid = threadIdx.x;
    
    if (varIdx >= numVars) return;
    
    const double* var_data = d_results + varIdx * totalBatchSize;
    
    double* shared_min = shared_mem;
    double* shared_max = shared_mem + blockDim.x;
    
    double local_min = 1e300;
    double local_max = -1e300;
    
    for (int i = tid; i < totalBatchSize; i += blockDim.x) {
        double val = var_data[i];
        if (val < local_min) local_min = val;
        if (val > local_max) local_max = val;
    }
    
    shared_min[tid] = local_min;
    shared_max[tid] = local_max;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (shared_min[tid + s] < shared_min[tid]) shared_min[tid] = shared_min[tid + s];
            if (shared_max[tid + s] > shared_max[tid]) shared_max[tid] = shared_max[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        d_min_values[varIdx] = shared_min[0];
        d_max_values[varIdx] = shared_max[0];
    }
}

bool calculateAllMinMaxOnGPU(
    const double* d_results,
    int numVars,
    int totalBatchSize,
    std::vector<double>& min_values,
    std::vector<double>& max_values,
    cudaStream_t stream = 0
) {
    if (!d_results || numVars <= 0 || totalBatchSize <= 0) {
        return false;
    }
    
    const int blockSize = 256;
    const int gridSize = numVars;
    
    double* d_min_values = nullptr;
    double* d_max_values = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&d_min_values, numVars * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_max_values, numVars * sizeof(double)));
    
    CHECK_CUDA_ERROR(cudaMemset(d_min_values, 0, numVars * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d_max_values, 0, numVars * sizeof(double)));
    
    size_t sharedMemSize = 2 * blockSize * sizeof(double);
    
    calculateAllMinMaxKernel<<<gridSize, blockSize, sharedMemSize, stream>>>(
        d_results, d_min_values, d_max_values, numVars, totalBatchSize
    );
    
    CHECK_CUDA_ERROR(cudaGetLastError());
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    
    min_values.resize(numVars);
    max_values.resize(numVars);
    CHECK_CUDA_ERROR(cudaMemcpy(min_values.data(), d_min_values, numVars * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR(cudaMemcpy(max_values.data(), d_max_values, numVars * sizeof(double), cudaMemcpyDeviceToHost));
    
    CHECK_CUDA_ERROR(cudaFree(d_min_values));
    CHECK_CUDA_ERROR(cudaFree(d_max_values));
    
    return true;
}

bool transposeResultsForDistribution(
    const double* d_input, 
    double* d_output, 
    int numVars, 
    int totalBatchSize,
    cudaStream_t stream = 0
) {
    if (!d_input || !d_output || numVars <= 0 || totalBatchSize <= 0) {
        return false;
    }
    
    dim3 blockDim(16, 16);
    dim3 gridDim(
        (totalBatchSize + blockDim.x - 1) / blockDim.x,
        (numVars + blockDim.y - 1) / blockDim.y
    );
    
    transposeForDistributionKernel<<<gridDim, blockDim, 0, stream>>>(
        d_input, d_output, numVars, totalBatchSize
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Transpose kernel failed: %s\n", cudaGetErrorString(err));
        return false;
    }
    
    return true;
}

__global__ void calculatePsiGPUInferFlame_kernel(int num_thread, int offset, const double *T, 
                                      const double *mean_mole_weight, double *psi) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_thread) return;
    
    int idx = index + offset;
    psi[idx] = mean_mole_weight[idx] / (8314.46261815324 * T[idx]);
}

__global__ void calculateRhoGPUInferFlame_kernel(int num_thread, int offset, const double *p, 
                                      const double *psi, double *rho) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_thread) return;
    
    int idx = index + offset;
    rho[idx] = p[idx] * psi[idx];
}

void calculatePsiGPUInferFlame(int threads_per_block, int num_thread, const double *T, 
                     const double *mean_mole_weight, double *d_psi, int offset) {
    dim3 blocks((num_thread + threads_per_block - 1) / threads_per_block);
    calculatePsiGPUInferFlame_kernel<<<blocks, threads_per_block>>>(num_thread, offset, T, 
                                                          mean_mole_weight, d_psi);
}

void calculateRhoGPUInferFlame(int threads_per_block, int num_thread, const double *p, 
                     const double *psi, double *rho, int offset) {
    dim3 blocks((num_thread + threads_per_block - 1) / threads_per_block);
    calculateRhoGPUInferFlame_kernel<<<blocks, threads_per_block>>>(num_thread, offset, p, 
                                                         psi, rho);
}

InferFlameWrapper::InferFlameWrapper(const std::string& metadataPath, 
                       const std::string& modelDir,
                       dfMatrixDataBase& dataBase)
    : dataBase_(dataBase) {
    try {
        manager_ = std::make_unique<InferFlameManagerGPU>(metadataPath, modelDir);
        std::cout << "InferFlameWrapper initialized successfully." << std::endl;
        std::cout << "Number of dimensions: " << getNumDimensions() << std::endl;
        std::cout << "Number of variables: " << getNumVariables() << std::endl;
        
        auto allVarNames = manager_->getVariableNames();
        int numVarsToSkip = getNumDimensions();
        
        std::cout << "All variable names from manager (" << allVarNames.size() << "):" << std::endl;
        for (size_t i = 0; i < allVarNames.size(); ++i) {
            std::cout << "  [" << i << "] " << allVarNames[i] << std::endl;
        }
        
        if (numVarsToSkip > 0 && allVarNames.size() > numVarsToSkip) {
            varNames_ = std::vector<std::string>(
                allVarNames.begin() + numVarsToSkip,
                allVarNames.end()
            );
            std::cout << "Skipped " << numVarsToSkip << " control variables, remaining " << varNames_.size() << " variables:" << std::endl;
        } else {
            varNames_ = allVarNames;
            std::cout << "Using all " << varNames_.size() << " variables:" << std::endl;
        }
        
        for (size_t i = 0; i < varNames_.size(); ++i) {
            std::cout << "  [" << i << "] " << varNames_[i] << std::endl;
        }
        
    } catch (const std::exception& e) {
        std::cerr << "Failed to initialize InferFlameWrapper: " << e.what() << std::endl;
        throw;
    }
}

InferFlameWrapper::~InferFlameWrapper() {
}

int InferFlameWrapper::getNumDimensions() const {
    return manager_ ? manager_->getNumDimensions() : 0;
}

int InferFlameWrapper::getNumVariables() const {
    return manager_ ? manager_->getNumVariables() : 0;
}

std::vector<std::string> InferFlameWrapper::getVariableNames() const {
    return varNames_;
}

double* InferFlameWrapper::getFieldPointer(const char* fieldAlias, location loc, position pos) {
    char mergedName[256];
    
    if (pos == position::internal) {
        sprintf(mergedName, "%s_%s", (loc == location::cpu) ? "h" : "d", fieldAlias);
    } else if (pos == position::boundary) {
        sprintf(mergedName, "%s_boundary_%s", (loc == location::cpu) ? "h" : "d", fieldAlias);
    }

    double* pointer = nullptr;
    auto it = dataBase_.fieldPointerMap.find(std::string(mergedName));
    if (it != dataBase_.fieldPointerMap.end()) {
        pointer = it->second;
    }
    
    if (pointer == nullptr) {
        fprintf(stderr, "Warning! getFieldPointer of %s returns nullptr!\n", mergedName);
    }
    
    return pointer;
}

bool InferFlameWrapper::update(bool rangeMode) {
    if (!manager_) {
        throw std::runtime_error("InferFlameManagerGPU not initialized");
    }

    auto startTime = std::chrono::high_resolution_clock::now();
    auto internalStartTime = startTime;
    auto boundaryStartTime = startTime;
    
    int internalPoints = dataBase_.cell_value_bytes / sizeof(double);
    int boundaryPoints = dataBase_.boundary_surface_value_bytes / sizeof(double);
    int numVars = getNumVariables();
    
    if (internalPoints <= 0 && boundaryPoints <= 0) {
        throw std::runtime_error("Both internal and boundary batch sizes are zero");
    }

    if (varNames_.empty()) {
        fprintf(stderr, "No variables found\n");
        return false;
    }

    const int N = 20;

    if (internalPoints > 0) {
        internalStartTime = std::chrono::high_resolution_clock::now();
        
        if (!dataBase_.d_CV0 || !dataBase_.d_CV1 || !dataBase_.d_CV2) {
            throw std::runtime_error("Database missing required internal control variables");
        }

        int batchSize = (internalPoints + N - 1) / N;

        for (int batch = 0; batch < N; batch++) {
            int batchStart = batch * batchSize;
            int currentBatchSize = std::min(batchSize, internalPoints - batchStart);
            
            if (currentBatchSize <= 0) break;

            double* d_batch_controlVariables = nullptr;
            CHECK_CUDA_ERROR(cudaMalloc(&d_batch_controlVariables, currentBatchSize * 3 * sizeof(double)));

            int blockSize = 256;
            int gridSize = (currentBatchSize + blockSize - 1) / blockSize;
            
            assembleControlVariablesKernel<<<gridSize, blockSize>>>(
                dataBase_.d_CV0 + batchStart,
                dataBase_.d_CV1 + batchStart,
                dataBase_.d_CV2 + batchStart,
                nullptr,
                nullptr,
                nullptr,
                d_batch_controlVariables,
                currentBatchSize,
                0
            );
            
            CHECK_CUDA_ERROR(cudaGetLastError());
            CHECK_CUDA_ERROR(cudaDeviceSynchronize());

            double* d_batch_results = manager_->interpolateAndInferOnDevice(
                d_batch_controlVariables,
                currentBatchSize,
                rangeMode
            );

            CHECK_CUDA_ERROR(cudaFree(d_batch_controlVariables));

            double* d_transposed_batch_results = nullptr;
            if (d_batch_results) {
                CHECK_CUDA_ERROR(cudaMalloc(&d_transposed_batch_results, numVars * currentBatchSize * sizeof(double)));
                
                if (!transposeResultsForDistribution(d_batch_results, d_transposed_batch_results, numVars, currentBatchSize)) {
                    fprintf(stderr, "Failed to transpose batch %d results\n", batch);
                    CHECK_CUDA_ERROR(cudaFree(d_transposed_batch_results));
                    continue;
                }
            }

            if (d_transposed_batch_results) {
                for (int i = 0; i < varNames_.size(); i++) {
                    const auto& varName = varNames_[i];
                    double* d_internal_target = getFieldPointer(varName.c_str(), location::gpu, position::internal);
                    
                    if (d_internal_target) {
                        double* d_src_batch = d_transposed_batch_results + i * currentBatchSize;
                        double* d_target_batch = d_internal_target + batchStart;
                        
                        cudaError_t err = cudaMemcpy(d_target_batch, d_src_batch, 
                                                    currentBatchSize * sizeof(double), 
                                                    cudaMemcpyDeviceToDevice);
                        
                        if (err != cudaSuccess) {
                            fprintf(stderr, "Failed to copy batch %d data for variable %s: %s\n", 
                                   batch, varName.c_str(), cudaGetErrorString(err));
                        }
                    }
                }
                
                CHECK_CUDA_ERROR(cudaFree(d_transposed_batch_results));
            }
        }

        int cell_thread = 512;
        calculatePsiGPUInferFlame(cell_thread, internalPoints, dataBase_.d_T, dataBase_.d_mean_molecular_weight, dataBase_.d_thermo_psi, 0);
        calculateRhoGPUInferFlame(cell_thread, internalPoints, dataBase_.d_p, dataBase_.d_thermo_psi, dataBase_.d_rho, 0);
        
        auto internalEndTime = std::chrono::high_resolution_clock::now();
        auto internalDuration = std::chrono::duration_cast<std::chrono::milliseconds>(internalEndTime - internalStartTime);
        printf("Internal field processing completed in %lld ms\n", internalDuration.count());
    }

    if (boundaryPoints > 0) {
        boundaryStartTime = std::chrono::high_resolution_clock::now();
        
        if (!dataBase_.d_boundary_CV0 || !dataBase_.d_boundary_CV1 || !dataBase_.d_boundary_CV2) {
            throw std::runtime_error("Database missing required boundary control variables");
        }

        double* d_boundary_controlVariables = nullptr;
        CHECK_CUDA_ERROR(cudaMalloc(&d_boundary_controlVariables, boundaryPoints * 3 * sizeof(double)));

        int blockSize = 256;
        int gridSize = (boundaryPoints + blockSize - 1) / blockSize;
        
        assembleControlVariablesKernel<<<gridSize, blockSize>>>(
            nullptr,
            nullptr,
            nullptr,
            dataBase_.d_boundary_CV0,
            dataBase_.d_boundary_CV1,
            dataBase_.d_boundary_CV2,
            d_boundary_controlVariables,
            0,
            boundaryPoints
        );
        
        CHECK_CUDA_ERROR(cudaGetLastError());
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());

        double* d_boundary_results = manager_->interpolateAndInferOnDevice(
            d_boundary_controlVariables,
            boundaryPoints,
            rangeMode
        );

        CHECK_CUDA_ERROR(cudaFree(d_boundary_controlVariables));

        double* d_transposed_boundary_results = nullptr;
        if (d_boundary_results) {
            CHECK_CUDA_ERROR(cudaMalloc(&d_transposed_boundary_results, numVars * boundaryPoints * sizeof(double)));
            
            if (!transposeResultsForDistribution(d_boundary_results, d_transposed_boundary_results, numVars, boundaryPoints)) {
                fprintf(stderr, "Failed to transpose boundary results\n");
                CHECK_CUDA_ERROR(cudaFree(d_transposed_boundary_results));
                d_transposed_boundary_results = nullptr;
            }
        }

        if (d_transposed_boundary_results) {
            for (int i = 0; i < varNames_.size(); i++) {
                const auto& varName = varNames_[i];
                double* d_boundary_target = getFieldPointer(varName.c_str(), location::gpu, position::boundary);
                
                if (d_boundary_target) {
                    double* d_src_boundary = d_transposed_boundary_results + i * boundaryPoints;
                    cudaError_t err = cudaMemcpy(d_boundary_target, d_src_boundary, 
                                                boundaryPoints * sizeof(double), 
                                                cudaMemcpyDeviceToDevice);
                    
                    if (err != cudaSuccess) {
                        fprintf(stderr, "Failed to copy boundary data for variable %s: %s\n", 
                               varName.c_str(), cudaGetErrorString(err));
                    }
                }
            }
            
            CHECK_CUDA_ERROR(cudaFree(d_transposed_boundary_results));
        }

        int boundary_thread = 32;
        int boundaryOffset = 0;
        cudaStream_t stream = 0;

        for (int i = 0; i < dataBase_.num_patches; i++) {
            if (dataBase_.patch_size[i] == 0) continue;

            calculatePsiGPUInferFlame(boundary_thread, dataBase_.patch_size[i], dataBase_.d_boundary_T, 
                           dataBase_.d_boundary_mean_molecular_weight, dataBase_.d_boundary_thermo_psi, boundaryOffset);
            calculateRhoGPUInferFlame(boundary_thread, dataBase_.patch_size[i], dataBase_.d_boundary_p, 
                           dataBase_.d_boundary_thermo_psi, dataBase_.d_boundary_rho, boundaryOffset);
            
            if (dataBase_.patch_type_T[i] == boundaryConditions::processor ||
                dataBase_.patch_type_T[i] == boundaryConditions::processorCyclic) {
                size_t threads_per_block = 32;
                size_t blocks_per_grid = (dataBase_.patch_size[i] + threads_per_block - 1) / threads_per_block;
                
                correct_internal_boundary_field_scalar<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    dataBase_.patch_size[i], 
                    boundaryOffset,
                    dataBase_.d_thermo_psi, 
                    dataBase_.d_boundary_face_cell, 
                    dataBase_.d_boundary_thermo_psi
                );
                
                correct_internal_boundary_field_scalar<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    dataBase_.patch_size[i], 
                    boundaryOffset,
                    dataBase_.d_rho, 
                    dataBase_.d_boundary_face_cell, 
                    dataBase_.d_boundary_rho
                );

                for (const auto& varName : varNames_) {
                    double* d_boundary_target = getFieldPointer(varName.c_str(), location::gpu, position::boundary);
                    double* d_internal_target = getFieldPointer(varName.c_str(), location::gpu, position::internal);
                    
                    if (d_boundary_target && d_internal_target) {
                        correct_internal_boundary_field_scalar<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                            dataBase_.patch_size[i], 
                            boundaryOffset,
                            d_internal_target, 
                            dataBase_.d_boundary_face_cell, 
                            d_boundary_target
                        );
                    }
                }
            }

            if (dataBase_.patch_type_T[i] == boundaryConditions::processor ||
                dataBase_.patch_type_T[i] == boundaryConditions::processorCyclic) {
                boundaryOffset += 2 * dataBase_.patch_size[i];
            } else {
                boundaryOffset += dataBase_.patch_size[i];
            }
        }
        
        auto boundaryEndTime = std::chrono::high_resolution_clock::now();
        auto boundaryDuration = std::chrono::duration_cast<std::chrono::milliseconds>(boundaryEndTime - boundaryStartTime);
        printf("Boundary field processing completed in %lld ms\n", boundaryDuration.count());
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    auto totalDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
    
    printf("InferFlame update completed successfully in %lld ms\n", totalDuration.count());
    printf("Summary: Internal points: %d, Boundary points: %d, Variables: %d\n", 
           internalPoints, boundaryPoints, numVars);

    return true;
}