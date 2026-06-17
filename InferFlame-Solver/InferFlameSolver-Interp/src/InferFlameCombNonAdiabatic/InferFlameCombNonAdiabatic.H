/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Copyright (C) 2011-2019 OpenFOAM Foundation
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

Class
    Foam::combustionModels::InferFlameCombNonAdiabatic

Description
    Partially stirred reactor turbulent combustion model.

    This model calculates a finite rate, based on both turbulence and chemistry
    time scales.  Depending on mesh resolution, the Cmix parameter can be used
    to scale the turbulence mixing time scale.

SourceFiles
    InferFlameCombNonAdiabatic.C

\*---------------------------------------------------------------------------*/

#ifndef InferFlameCombNonAdiabatic_H
#define InferFlameCombNonAdiabatic_H
#include "InferFlameComb.H"
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
namespace Foam
{
namespace combustionModels
{

/*---------------------------------------------------------------------------*\
                            Class InferFlameCombNonAdiabatic Declaration
\*---------------------------------------------------------------------------*/

template<class ReactionThermo>
class InferFlameCombNonAdiabatic
:
    public InferFlameComb<ReactionThermo>
{  
 public:
    //- Runtime type information
    TypeName("InferFlameCombNonAdiabatic");

    // Constructors
    InferFlameCombNonAdiabatic
    (
        const word& modelType,
        ReactionThermo& thermo,
        const compressibleTurbulenceModel& turb,
        const word& combustionProperties
    );

    InferFlameManager *InferFlame;
    scalar convergenceTol;
    label HeIndex, TIndex, PVIndex, maxIterations;

    //- Destructor
    virtual ~InferFlameCombNonAdiabatic(){};

    virtual void correct();

    void correctHeBoundaries(fvPatchScalarField& HeFieldBfi, const fvPatchScalarField& TBfi, label patchID);

    void correctHeInternal(volScalarField& field, const volScalarField& T);

    double calculateEnergy(const scalar temperature, std::vector<double> controlVars);

    int findIndex(const std::string varName, std::vector<std::string>& varNameVector, bool subStringModel = false);

};
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace combustionModels
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#ifdef NoRepository
    #include "InferFlameCombNonAdiabatic.C"
#endif


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
