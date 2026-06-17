/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Copyright (C) 2011-2018 OpenFOAM Foundation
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

\*---------------------------------------------------------------------------*/

#include "InferFlameCombNonAdiabatic.H"
#include "fixedValueFvPatchFields.H"

template<class ReactionThermo>
Foam::combustionModels::InferFlameCombNonAdiabatic<ReactionThermo>::InferFlameCombNonAdiabatic(
    const word& modelType,
    ReactionThermo& thermo,
    const compressibleTurbulenceModel& turb,
    const word& combustionProperties
)
: InferFlameComb<ReactionThermo>(modelType, thermo, turb, combustionProperties){
    InferFlame = InferFlameComb<ReactionThermo>::InferFlame;
    auto& varNames = InferFlame->variableNames;

    const word HeName(this->coeffs().lookup("HeName"));
    HeIndex = findIndex(HeName, varNames);
    Info << "HeName: " << HeName << nl;
    Info << "HeIndex: " << HeIndex << nl;

    auto PVName = varNames[findIndex("SOURCE_CV", varNames, true)];
    Info << "Found sourcePVName: " << PVName << nl;

    PVIndex = findIndex(PVName.substr(PVName.size() - 3), varNames);
    Info << "PVIndex: " << PVIndex << nl;

    TIndex = findIndex("T", varNames) - InferFlame->numDimensions;
    Info << "TIndex: " << TIndex << nl;

    maxIterations = this->coeffs().lookupOrDefault("maxIterations", 30);
    convergenceTol = this->coeffs().lookupOrDefault("convergenceTol", 1e-5);
    Info << "maxIterations: " << maxIterations << nl;
    Info << "convergenceTol: " << convergenceTol << nl;

    volScalarField& He = *(InferFlameComb<ReactionThermo>::indexToCVRef[HeIndex]);
    volScalarField& T = *(InferFlameComb<ReactionThermo>::indexToVarRef[TIndex]);

    Info << "He field name: " << He.name() << nl;
    Info << "T field name: " << T.name() << nl;

    if (!He.headerOk())
    {
        Info<< "Initializing He field..." << nl;
        Info<< "Original He field boundary types:" << nl;
        He.dimensions().reset(thermo.he().dimensions());
        forAll(He.boundaryField(), patchi)
        {
            Info<< "  " << He.mesh().boundary()[patchi].name() 
                << ": " << He.boundaryField()[patchi].type() << nl;
        }
        forAll(He.boundaryField(), patchi)
        {
            const word& originalType = T.boundaryField()[patchi].type();
            word processedType = originalType; 
            if (processedType == "codedFixedValue") {
                processedType = "fixedValue"; 
            }
            He.boundaryFieldRef().set
            (
                patchi,
                fvPatchField<scalar>::New
                (
                    processedType,                    
                    He.mesh().boundary()[patchi], 
                    He                            
                )
            );
        }

        correctHeInternal(He, T);
        
        Info<< "After type assignment, He field boundary types:" << nl;
        forAll(He.boundaryField(), patchi)
        {
            Info<< "  " << He.mesh().boundary()[patchi].name() 
                << ": " << He.boundaryField()[patchi].type() << nl;
        }
        
        forAll(He.boundaryField(), patchi)
        {
            correctHeBoundaries(
                const_cast<fvPatchScalarField&>(He.boundaryField()[patchi]),
                T.boundaryField()[patchi],
                patchi
            );
        }
        Info<< "He dimension: " <<He.dimensions() << nl;
        Info<< "He field initialization complete" << nl;
    }
}

template<class ReactionThermo>
void Foam::combustionModels::InferFlameCombNonAdiabatic<ReactionThermo>::correct() 
{
    volScalarField& He = *(InferFlameComb<ReactionThermo>::indexToCVRef[HeIndex]);
    volScalarField& T = *(InferFlameComb<ReactionThermo>::indexToVarRef[TIndex]);
    volScalarField::Boundary T_boundaryFields(T.boundaryField());
    forAll(He.boundaryField(), patchi)
    {
        if (isA<fixedValueFvPatchScalarField>(He.boundaryField()[patchi]))
        {
            correctHeBoundaries(
                const_cast<fvPatchScalarField&>(He.boundaryField()[patchi]),
                T.boundaryField()[patchi],
                patchi
            );
        }
    }
    InferFlameComb<ReactionThermo>::correct();
    forAll(T.boundaryField(), patchi)
        if (isA<fixedValueFvPatchScalarField>(T.boundaryField()[patchi]))
            T.boundaryFieldRef()[patchi] == T_boundaryFields[patchi];
}

template<class ReactionThermo>
void Foam::combustionModels::InferFlameCombNonAdiabatic<ReactionThermo>::correctHeBoundaries(
    fvPatchScalarField& HeFieldBfi, const fvPatchScalarField& TBfi, label patchID
){
    std::vector<double> cv(InferFlame->numDimensions);
    List<fvPatchScalarField*> cvFvPatchFieldRef(InferFlame->numDimensions);
    for (int i = 0; i < InferFlame->numDimensions; i++) 
        cvFvPatchFieldRef[i] = &const_cast<fvPatchScalarField&>(
            InferFlameComb<ReactionThermo>::indexToCVRef[i]->boundaryField()[patchID]
        );
    forAll(HeFieldBfi, pCellI) {
        for (int i = 0; i < InferFlame->numDimensions; i++) cv[i] = (*cvFvPatchFieldRef[i])[pCellI];
        HeFieldBfi[pCellI] = calculateEnergy(TBfi[pCellI], cv);
    }
    if (isA<fixedValueFvPatchScalarField>(HeFieldBfi)){
        auto& fixedHePatch = refCast<fixedValueFvPatchScalarField>(HeFieldBfi);
        fixedHePatch.updateCoeffs();
    }
}

template<class ReactionThermo>
void Foam::combustionModels::InferFlameCombNonAdiabatic<ReactionThermo>::correctHeInternal(
    volScalarField& field, const volScalarField& T
){
    std::vector<double> cv(InferFlame->numDimensions);
    forAll(field, cellI) {
        for (int i = 0; i < InferFlame->numDimensions; i++) 
            cv[i] = (*InferFlameComb<ReactionThermo>::indexToCVRef[i])[cellI];
        field[cellI] = calculateEnergy(T[cellI], cv);
    }
}

template<class ReactionThermo>
double Foam::combustionModels::InferFlameCombNonAdiabatic<ReactionThermo>::calculateEnergy(
    const scalar temperature, std::vector<double> cv
){
    std::vector<double> HePrefix(cv.begin(), cv.begin() + HeIndex);
    auto HeBounds = InferFlame->interpolate(HePrefix, true);
    scalar lowerBound = HeBounds[0], upperBound = HeBounds[1], currentHe = 0.0;
    int remainingIterations = maxIterations;
    while (remainingIterations--) {
        currentHe = 0.5 * (lowerBound + upperBound);
        auto adjustedcv = cv;
        adjustedcv[HeIndex] = currentHe;
        std::vector<double> PVPrefix(adjustedcv.begin(), adjustedcv.begin() + PVIndex);

        scalar estimatedTemp = InferFlame->interpolate(adjustedcv, false, TIndex)[0];
        if (estimatedTemp < temperature) {
            lowerBound = currentHe;
        } else {
            upperBound = currentHe;
        }
        if (std::abs(lowerBound - upperBound) < convergenceTol)
            break;
    }
    return currentHe;
}


template<class ReactionThermo>
int Foam::combustionModels::InferFlameCombNonAdiabatic<ReactionThermo>::
findIndex(const std::string varName, std::vector<std::string>& varNameVector, bool subStringModel){
    for (int i = 0; i < varNameVector.size(); i++)
        if ((varName == varNameVector[i]) || (subStringModel && varNameVector[i].find(varName) != Foam::string::npos))
            return i;
    return -1;
}