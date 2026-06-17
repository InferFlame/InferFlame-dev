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
    Foam::combustionModels::InferFlameCombNN

Description
    Partially stirred reactor turbulent combustion model.

    This model calculates a finite rate, based on both turbulence and chemistry
    time scales.  Depending on mesh resolution, the Cmix parameter can be used
    to scale the turbulence mixing time scale.

SourceFiles
    InferFlameCombNN.C

\*---------------------------------------------------------------------------*/

#ifndef InferFlameCombNN_H
#define InferFlameCombNN_H

#include "InferFlameManagerNNCPU.h"
#include "ChemistryCombustion.H"
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace combustionModels
{

/*---------------------------------------------------------------------------*\
                            Class InferFlameCombNN Declaration
\*---------------------------------------------------------------------------*/

template<class ReactionThermo>
class InferFlameCombNN
:
    public ChemistryCombustion<ReactionThermo>
{
 protected:

    InferFlameManagerNNCPU *InferFlame;
    List<volScalarField*> indexToVarRef, indexToCVRef;

 public:
    //- Runtime type information
    TypeName("InferFlameCombNN");

    // Constructors
    InferFlameCombNN
    (
        const word& modelType,
        ReactionThermo& thermo,
        const compressibleTurbulenceModel& turb,
        const word& combustionProperties
    );

    //- Destructor
    virtual ~InferFlameCombNN(){
        delete InferFlame;
    };

    virtual void correct();

    virtual void correct(InferFlameManagerNNCPU*, List<volScalarField*>&, List<volScalarField*>&);

    volScalarField* createField(const word&);

    virtual tmp<fvScalarMatrix> R(volScalarField& Y) const;

    virtual tmp<volScalarField> Qdot() const;

    void applyIgnition();

    bool needIgnition_;
    scalar ignitionTime_;
    scalar ignitionDuration_;
    vector ignitionPosition_;
    scalar ignitionDiameter_;
    word pvName_;
    scalar pvValue_;
};
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace combustionModels
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#ifdef NoRepository
    #include "InferFlameCombNN.C"
#endif


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
