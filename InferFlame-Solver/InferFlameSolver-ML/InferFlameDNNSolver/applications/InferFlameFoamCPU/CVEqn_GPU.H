#ifdef GPUSolverNew_
{
    label flag_mpi_init;
    MPI_Initialized(&flag_mpi_init);
    if(flag_mpi_init) MPI_Barrier(PstreamGlobals::MPI_COMM_FOAM);

    {
        CV0Eqn_GPU.process();
        CV0Eqn_GPU.sync();

        double *h_CV0 = dfDataBase.getFieldPointer("CV0", location::cpu, position::internal);
        double *h_boundary_CV0 = dfDataBase.getFieldPointer("CV0", location::cpu, position::boundary);
        CV0Eqn_GPU.postProcess(h_CV0, h_boundary_CV0);
        DEBUG_TRACE;

        // copy h_y to Y(cpu)
        // offset = 0;
        // forAll(Y, i)
        // {
        volScalarField& CV0_ = CV0;
            memcpy(&CV0_[0], h_CV0, CV0_.size() * sizeof(double));
            CV0_.correctBoundaryConditions();
        // }
        DEBUG_TRACE;

        fflush(stderr);
    }
}

{
    label flag_mpi_init;
    MPI_Initialized(&flag_mpi_init);
    if(flag_mpi_init) MPI_Barrier(PstreamGlobals::MPI_COMM_FOAM);

    {
        CV1Eqn_GPU.process();
        CV1Eqn_GPU.sync();

        double *h_CV1 = dfDataBase.getFieldPointer("CV1", location::cpu, position::internal);
        double *h_boundary_CV1 = dfDataBase.getFieldPointer("CV1", location::cpu, position::boundary);
        CV1Eqn_GPU.postProcess(h_CV1, h_boundary_CV1);
        DEBUG_TRACE;

        // copy h_y to Y(cpu)
        // offset = 0;
        // forAll(Y, i)
        // {
        volScalarField& CV1_ = CV1;
            memcpy(&CV1_[0], h_CV1, CV1_.size() * sizeof(double));
            CV1_.correctBoundaryConditions();
        // }
        DEBUG_TRACE;

        fflush(stderr);
    }
}

{
    label flag_mpi_init;
    MPI_Initialized(&flag_mpi_init);
    if(flag_mpi_init) MPI_Barrier(PstreamGlobals::MPI_COMM_FOAM);

    {
        CV2Eqn_GPU.process();
        CV2Eqn_GPU.sync();

        double *h_CV2 = dfDataBase.getFieldPointer("CV2", location::cpu, position::internal);
        double *h_boundary_CV2 = dfDataBase.getFieldPointer("CV2", location::cpu, position::boundary);
        CV2Eqn_GPU.postProcess(h_CV2, h_boundary_CV2);
        DEBUG_TRACE;

        // copy h_y to Y(cpu)
        // offset = 0;
        // forAll(Y, i)
        // {
        volScalarField& CV2_ = CV2;
            memcpy(&CV2_[0], h_CV2, CV2_.size() * sizeof(double));
            CV2_.correctBoundaryConditions();
        // }
        DEBUG_TRACE;

        fflush(stderr);
    }
}
#else
    #include "CVEqn.H"
#endif