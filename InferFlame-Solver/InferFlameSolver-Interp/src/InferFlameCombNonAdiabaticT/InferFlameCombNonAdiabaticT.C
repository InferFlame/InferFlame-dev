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

#include "InferFlameCombNonAdiabaticT.H"
#include "fixedValueFvPatchFields.H"

template<class ReactionThermo>
Foam::combustionModels::InferFlameCombNonAdiabaticT<ReactionThermo>::InferFlameCombNonAdiabaticT(
    const word& modelType,
    ReactionThermo& thermo,
    const compressibleTurbulenceModel& turb,
    const word& combustionProperties
)
: InferFlameComb<ReactionThermo>(modelType, thermo, turb, combustionProperties)
{
    InferFlame = InferFlameComb<ReactionThermo>::InferFlame;
    auto& varNames = InferFlame->variableNames;
    T_Table_MIN = this->coeffs().lookupOrDefault("minTemperature", 1400.0);
    Info << "min_T is set as: " << T_Table_MIN << nl;
    if (isSpeciesInInferFlame.empty())
    {
        isSpeciesInInferFlame.resize(varNames.size(), false);
        
        const auto& species =  this->chemistryPtr_->thermo().composition().species();

        
        forAll(varNames, i)
        {
            if (species.contains(varNames[i]))
            {
                isSpeciesInInferFlame[i] = true;
                Info << "Variable '" << varNames[i] << "' is a species" << nl;
            }
        }
        
        Info << "Total species in InferFlame: " 
             << std::count(isSpeciesInInferFlame.begin(), isSpeciesInInferFlame.end(), true)
             << " out of " << varNames.size() << " variables" << nl;
    }

    const word HeName(this->coeffs().lookup("HeName"));
    HeIndex = findIndex(HeName, varNames);
    Info << "HeName: " << HeName << nl;
    Info << "HeIndex: " << HeIndex << nl;

    if (HeIndex != -1 && isSpeciesInInferFlame[HeIndex])
    {
        WarningInFunction 
            << "HeName '" << HeName << "' is marked as a species!" << endl;
    }

    auto PVName = varNames[findIndex("SOURCE_CV", varNames, true)];
    Info << "Found sourcePVName: " << PVName << nl;

    PVIndex = findIndex(PVName.substr(PVName.size() - 3), varNames);
    Info << "PVIndex: " << PVIndex << nl;

    TIndex = findIndex("T", varNames) - InferFlame->numDimensions;
    Info << "TIndex: " << TIndex << nl;

    if (TIndex >= 0 && TIndex < isSpeciesInInferFlame.size() && isSpeciesInInferFlame[TIndex])
    {
        WarningInFunction 
            << "Temperature 'T' is marked as a species!" << endl;
    }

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
void Foam::combustionModels::InferFlameCombNonAdiabaticT<ReactionThermo>::correct() 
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
    correctY();
}

template<class ReactionThermo>
void Foam::combustionModels::InferFlameCombNonAdiabaticT<ReactionThermo>::correctY()
{
    volScalarField& T = *(InferFlameComb<ReactionThermo>::indexToVarRef[TIndex]); 
    std::vector<double> cv(InferFlame->numDimensions);
    
    forAll(T, cellI) 
    {
        for (int i = 0; i < InferFlame->numDimensions; i++) 
        {
            cv[i] = (*InferFlameComb<ReactionThermo>::indexToCVRef[i])[cellI];
        }
        
        std::vector<double> cv_(cv);
        cv_[PVIndex] = 1e10;
        scalar t_ = InferFlame->interpolate(cv_)[TIndex];
        scalar cellTemp = t_;
        if (cellTemp > T_Table_MIN)
            continue;
        cv[HeIndex] = calculateEnergy(T_Table_MIN, cv_, 10);
        
        auto variableData = InferFlame->interpolate(cv);
        if (variableData.empty()) 
        {
            WarningInFunction << "InferFlame interpolation failed in cell " << cellI << endl;
            continue;
        }
        
        for (int i = 0; i < InferFlame->numVariables; i++)
        {
            if(isSpeciesInInferFlame[i + InferFlame->numDimensions])
            {
                (*InferFlameComb<ReactionThermo>::indexToVarRef[i])[cellI] = variableData[i];
            }
        }
    }
    
    forAll(T.boundaryField(), patchi)
    {
        forAll(T.boundaryField()[patchi], pcelli)
        {
            for (int i = 0; i < InferFlame->numDimensions; i++) 
            {
                auto& cvfvPatchRef = (*InferFlameComb<ReactionThermo>::indexToCVRef[i]).boundaryField()[patchi];
                cv[i] = cvfvPatchRef[pcelli];
            }
            
            std::vector<double> cv_(cv);
            cv_[PVIndex] = 1e10;
            scalar t_ = InferFlame->interpolate(cv_)[TIndex];
            scalar cellTemp = t_;
            if (cellTemp > T_Table_MIN)
                continue;
            cv[HeIndex] = calculateEnergy(T_Table_MIN, cv_, 10);
            
            auto variableData = InferFlame->interpolate(cv);
            if (variableData.empty()) 
            {
                continue;
            }
            
            for (int i = 0; i < InferFlame->numVariables; i++)
            {
                if(isSpeciesInInferFlame[i + InferFlame->numDimensions])
                {
                    auto& varfvPatchRef = const_cast<fvPatchScalarField&>(
                        (*InferFlameComb<ReactionThermo>::indexToVarRef[i]).boundaryField()[patchi]
                    );
                    varfvPatchRef[pcelli] = variableData[i];
                }
            }
        }
    }
}

// template<class ReactionThermo>
// void Foam::combustionModels::InferFlameCombNonAdiabaticT<ReactionThermo>::correctY()
// {
//     volScalarField& T = *(InferFlameComb<ReactionThermo>::indexToVarRef[TIndex]); 
//     std::vector<double> cv(InferFlame->numDimensions);
    
//     forAll(T, cellI) 
//     {
//         for (int i = 0; i < InferFlame->numDimensions; i++) 
//         {
//             cv[i] = (*InferFlameComb<ReactionThermo>::indexToCVRef[i])[cellI];
//         }
        
//         scalar cellTemp = T[cellI];
//         if (cellTemp > T_Table_MIN)
//             continue;
//         cv[HeIndex] = calculateEnergy(T_Table_MIN, cv);
        
//         auto variableData = InferFlame->interpolate(cv);
//         if (variableData.empty()) 
//         {
//             WarningInFunction << "InferFlame interpolation failed in cell " << cellI << endl;
//             continue;
//         }
        
//         for (int i = 0; i < InferFlame->numVariables; i++)
//         {
//             if(isSpeciesInInferFlame[i + InferFlame->numDimensions])
//             {
//                 (*InferFlameComb<ReactionThermo>::indexToVarRef[i])[cellI] = variableData[i];
//             }
//         }
//     }
    
//     forAll(T.boundaryField(), patchi)
//     {
//         forAll(T.boundaryField()[patchi], pcelli)
//         {
//             for (int i = 0; i < InferFlame->numDimensions; i++) 
//             {
//                 auto& cvfvPatchRef = (*InferFlameComb<ReactionThermo>::indexToCVRef[i]).boundaryField()[patchi];
//             }
            
//             scalar boundaryTemp = T.boundaryField()[patchi][pcelli];
//             if (boundaryTemp > T_Table_MIN)
//                 continue;
//             cv[HeIndex] = calculateEnergy(T_Table_MIN, cv, 10);
            
//             auto variableData = InferFlame->interpolate(cv);
//             if (variableData.empty()) 
//             {
//                 continue;
//             }
            
//             for (int i = 0; i < InferFlame->numVariables; i++)
//             {
//                 if(isSpeciesInInferFlame[i + InferFlame->numDimensions])
//                 {
//                     auto& varfvPatchRef = const_cast<fvPatchScalarField&>(
//                         (*InferFlameComb<ReactionThermo>::indexToVarRef[i]).boundaryField()[patchi]
//                     );
//                     varfvPatchRef[pcelli] = variableData[i];
//                 }
//             }
//         }
//     }
// }


template<class ReactionThermo>
void Foam::combustionModels::InferFlameCombNonAdiabaticT<ReactionThermo>::correctHeBoundaries(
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
void Foam::combustionModels::InferFlameCombNonAdiabaticT<ReactionThermo>::correctHeInternal(
    volScalarField& field, const volScalarField& T
){
    std::vector<double> cv(InferFlame->numDimensions);
    forAll(field, cellI) {
        for (int i = 0; i < InferFlame->numDimensions; i++) 
            cv[i] = (*InferFlameComb<ReactionThermo>::indexToCVRef[i])[cellI];
        field[cellI] = calculateEnergy(T[cellI], cv);
    }
}

// template<class ReactionThermo>
// double Foam::combustionModels::InferFlameCombNonAdiabaticT<ReactionThermo>::calculateEnergy(
//     const scalar temperature, std::vector<double> cv
// ){
//     std::vector<double> HePrefix(cv.begin(), cv.begin() + HeIndex);
//     auto HeBounds = InferFlame->interpolate(HePrefix, true);
//     scalar lowerBound = HeBounds[0], upperBound = HeBounds[1], currentHe = 0.0;
//     int remainingIterations = maxIterations;
//     while (remainingIterations--) {
//         currentHe = 0.5 * (lowerBound + upperBound);
//         auto adjustedcv = cv;
//         adjustedcv[HeIndex] = currentHe;
//         std::vector<double> PVPrefix(adjustedcv.begin(), adjustedcv.begin() + PVIndex);

//         scalar estimatedTemp = InferFlame->interpolate(adjustedcv, false, TIndex)[0];
//         if (estimatedTemp < temperature) {
//             lowerBound = currentHe;
//         } else {
//             upperBound = currentHe;
//         }
//         if (std::abs(lowerBound - upperBound) < convergenceTol)
//             break;
//     }
//     return currentHe;
// }

template<class ReactionThermo>
double Foam::combustionModels::InferFlameCombNonAdiabaticT<ReactionThermo>::calculateEnergy(
    const scalar temperature, 
    std::vector<double> cv,
    int iterMax
)
{
    int maxIterToUse = (iterMax == -1) ? maxIterations : iterMax;
    
    std::vector<double> HePrefix(cv.begin(), cv.begin() + HeIndex);
    auto HeBounds = InferFlame->interpolate(HePrefix, true);
    scalar lowerBound = HeBounds[0], upperBound = HeBounds[1], currentHe = 0.0;
    int remainingIterations = maxIterToUse;
    
    while (remainingIterations--) {
        currentHe = 0.5 * (lowerBound + upperBound);
        auto adjustedcv = cv;
        adjustedcv[HeIndex] = currentHe;
        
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
int Foam::combustionModels::InferFlameCombNonAdiabaticT<ReactionThermo>::
findIndex(const std::string varName, std::vector<std::string>& varNameVector, bool subStringModel){
    for (int i = 0; i < varNameVector.size(); i++)
        if ((varName == varNameVector[i]) || (subStringModel && varNameVector[i].find(varName) != Foam::string::npos))
            return i;
    return -1;
}