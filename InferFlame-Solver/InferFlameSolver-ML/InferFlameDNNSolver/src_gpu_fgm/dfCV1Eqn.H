#pragma once

#include "AmgXSolver.H"
#include <amgx_c.h>
#include "dfMatrixDataBase.H"
#include "dfMatrixOpBase.H"

class dfCV1Eqn
{
    dfMatrixDataBase &dataBase_;

    // cuda resource
    cudaStream_t stream;
#ifdef USE_GRAPH
    // one graph for one eqn before using self-developed solver
    cudaGraph_t graph_pre, graph_post;
    cudaGraphExec_t graph_instance_pre, graph_instance_post;
    bool pre_graph_created=false;
    bool post_graph_created=false;
#endif

    // constant values -- basic
    std::string mode_string;
    std::string setting_path;

    // constant values -- amgx solvers
    AmgXSolver *ESolver = nullptr;
    int num_iteration = 0;

    // constant fields - boundary
    std::vector<int> patch_type;
    
    // // non-constant fields - internal
    
    // // non-constant fields - boundary
    
    // boundary coeff fields
    double *d_value_internal_coeffs = nullptr;
    double *d_value_boundary_coeffs = nullptr;
    double *d_gradient_internal_coeffs = nullptr;
    double *d_gradient_boundary_coeffs = nullptr;

    // non-constant fields - ldu
    double *d_ldu = nullptr;
    double *d_lower = nullptr;
    double *d_upper = nullptr;
    double *d_extern = nullptr;
    double *d_diag = nullptr;
    double *d_source = nullptr;
    double *d_internal_coeffs = nullptr;
    double *d_boundary_coeffs = nullptr;

    // non-constant fields - csr
    double *d_A = nullptr;
    double *d_b = nullptr;

    // field pointer map
    std::unordered_map<std::string, double*> fieldPointerMap;

public:
    // constructor
    dfCV1Eqn(dfMatrixDataBase &dataBase)
        : dataBase_(dataBase) {}

    // destructor
    ~dfCV1Eqn(){}

    // member function

    // getter function
    double* getFieldPointer(const char* fieldAlias, location loc, position pos);

    // initialization
    void setConstantValues(const std::string &mode_string, const std::string &setting_path); 
    void setConstantFields(const std::vector<int> patch_type);
    void createNonConstantFieldsInternal();
    void createNonConstantFieldsBoundary();
    void createNonConstantLduAndCsrFields();
    void initNonConstantFields(const double *CV1, const double *boundary_CV1);

    void cleanCudaResources();

    // run equation
    void preProcess();
    void process();
    void postProcess(double *h_CV1, double *h_boundary_CV1);

    void solve();
    void sync();

};