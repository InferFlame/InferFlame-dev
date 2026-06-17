#ifndef InferFlameWRAPPER_H
#define InferFlameWRAPPER_H

#include <string>
#include <vector>
#include <memory>
#include "dfMatrixDataBase.H"
#include "dfMatrixOpBase.H"
#include "InferFlameManagerGPU.H"

class InferFlameWrapper {
public:
    enum class location { cpu, gpu };
    enum class position { internal, boundary };
    cudaStream_t stream;
    InferFlameWrapper(const std::string& metadataPath, 
               const std::string& modelDir,
               dfMatrixDataBase& dataBase);
    ~InferFlameWrapper();

    int getNumDimensions() const;
    int getNumVariables() const;
    std::vector<std::string> getVariableNames() const;
    double* getFieldPointer(const char* fieldAlias, location loc, position pos);
    
    bool update(bool rangeMode = false);

private:
    // bool distributeResultsToDatabase(double* d_results);
    
    dfMatrixDataBase& dataBase_;
    std::unique_ptr<InferFlameManagerGPU> manager_;
    std::vector<std::string> varNames_;
};

#endif // InferFlameWRAPPER_H