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

#include "InferFlameComb.H"

template<class ReactionThermo>
Foam::combustionModels::InferFlameComb<ReactionThermo>::InferFlameComb
(
    const word& modelType,
    ReactionThermo& thermo,
    const compressibleTurbulenceModel& turb,
    const word& combustionProperties
)
:
ChemistryCombustion<ReactionThermo>(modelType, thermo, turb, combustionProperties){   
    InferFlame = new InferFlameManager(word(this->coeffs().lookup("InferFlameDir")));
    HashTable<word, word> mapNameToName;
    if(this->coeffs().found("mapNameToName") && this->coeffs().isDict("mapNameToName")){
        auto myDict = this->coeffs().subDict("mapNameToName");
        forAllConstIter(dictionary, myDict, iter)
        {
            const word& key = iter().keyword(), value = iter().stream();
            mapNameToName.insert(key, value);
            Info << "Key: " << key << ", Value: " << value << endl;
        }
    }
    const objectRegistry& registry = this->mesh().thisDb();
    Info << "Found volScalarField: " << endl;
    forAllConstIter(objectRegistry, registry, iter)
        if (iter()->type() == volScalarField::typeName)
            Info << iter()->name() << endl;
    for (label i = 0; i < InferFlame->numDimensions + InferFlame->numVariables; i++) {
        word InferFlameVarNamei(InferFlame->variableNames[i]);
        if (mapNameToName.found(InferFlameVarNamei)) InferFlameVarNamei = mapNameToName[InferFlameVarNamei];
        if (!this->mesh().objectRegistry::foundObject<volScalarField>(InferFlameVarNamei)){
            Info << InferFlameVarNamei << " is automatically created! " << nl;
            createField(InferFlameVarNamei);
        } else Info << InferFlameVarNamei << " has been registed! " << nl;
        if (i < InferFlame->numDimensions) indexToCVRef.append(
            &const_cast<volScalarField&>(
                this->mesh().objectRegistry::lookupObject<volScalarField>(InferFlameVarNamei)
            )
        );
        else indexToVarRef.append(
            &const_cast<volScalarField&>(
                this->mesh().objectRegistry::lookupObject<volScalarField>(InferFlameVarNamei)
            )
        );
    }
    
    needIgnition_ = this->coeffs().lookupOrDefault("needIgnition", false);
    ignitionTime_ = this->coeffs().lookupOrDefault("ignitionTime", 0.0);
    ignitionDuration_ = this->coeffs().lookupOrDefault("ignitionDuration", 0.0);
    ignitionPosition_ = this->coeffs().lookupOrDefault("ignitionPosition", vector::zero);
    ignitionDiameter_ = this->coeffs().lookupOrDefault("ignitionDiameter", 0.0);
    pvName_ = this->coeffs().lookupOrDefault("pvName", word("CV1"));
    pvValue_ = this->coeffs().lookupOrDefault("pvValue", 0.0);
}

template<class ReactionThermo>
Foam::volScalarField* Foam::combustionModels::InferFlameComb<ReactionThermo>::createField(const word& name) 
{
    const dimensionSet dims = 
        (name == "cp") 
            ? dimensionSet(0, 2, -2, -1, 0, 0, 0)
        : (name.find("D_") != std::string::npos) 
            ? dimensionSet(1, -1, -1, 0, 0, 0, 0)  
        : (name.find("SOURCE") != std::string::npos || 
           name.find("PROD")   != std::string::npos ||
           name.find("CONS")   != std::string::npos)
            ? dimensionSet(1, -3, -1, 0, 0, 0, 0)   
        : dimensionSet(0, 0, 0, 0, 0, 0, 0);   

    return new volScalarField(
        IOobject(
            name, 
            this->mesh().time().timeName(), 
            this->mesh(),
            IOobject::READ_IF_PRESENT, 
            IOobject::AUTO_WRITE
        ),
        this->mesh(), 
        dimensionedScalar(name, dims, 0.0)
    );
}

template<class ReactionThermo>
void Foam::combustionModels::InferFlameComb<ReactionThermo>::correct(){
    applyIgnition();
    correct(InferFlame, indexToCVRef, indexToVarRef);
}

template<class ReactionThermo>
void Foam::combustionModels::InferFlameComb<ReactionThermo>::correct(InferFlameManager* InferFlameTable,
     List<volScalarField*>& CVIndex,
      List<volScalarField*>& VarIndex
    )
{
    std::vector<double> cv(InferFlameTable->numDimensions);
    forAll(*VarIndex[0], celli){
        for (int i = 0; i < InferFlameTable->numDimensions; i++)  cv[i] = (*CVIndex[i])[celli];
        auto variableData = InferFlameTable->interpolate(cv);
        for (int i = 0; i < InferFlameTable->numVariables; i++) (*VarIndex[i])[celli] = variableData[i];
    }
    List<fvPatchScalarField*> cvFvPatchFieldRef(InferFlameTable->numDimensions);
    List<fvPatchScalarField*> varFvPatchFieldRef(InferFlameTable->numVariables);
    forAll(VarIndex[0]->boundaryField(), patchi) {
        for (int i = 0; i < InferFlameTable->numDimensions; i++)
            cvFvPatchFieldRef[i] = &const_cast<fvPatchScalarField&>(
                CVIndex[i]->boundaryField()[patchi]
            );
        for (int i = 0; i < InferFlameTable->numVariables; i++)
            varFvPatchFieldRef[i] = &const_cast<fvPatchScalarField&>(
                VarIndex[i]->boundaryField()[patchi]
            );
        forAll(*cvFvPatchFieldRef[0], pcelli){
            for (int i = 0; i < InferFlameTable->numDimensions; i++) cv[i] = (*cvFvPatchFieldRef[i])[pcelli];
            auto variableData = InferFlameTable->interpolate(cv);
            for (int i = 0; i < InferFlameTable->numVariables; i++) (*varFvPatchFieldRef[i])[pcelli] = variableData[i];
        }
    }
}

template<class ReactionThermo>
void Foam::combustionModels::InferFlameComb<ReactionThermo>::applyIgnition()
{
    if (needIgnition_)
    {
        if (this->mesh().time().value() >= ignitionTime_ &&
        this->mesh().time().value() <= ignitionTime_ + ignitionDuration_)
        {
            volScalarField& PV = const_cast<volScalarField&>(
                this->mesh().objectRegistry::lookupObject<volScalarField>(pvName_)
            );
            forAll(PV, cellI)
            {
                const point& cellCentre = this->mesh().C()[cellI];
                scalar dist = mag(cellCentre - ignitionPosition_);
                if (dist <= 0.5 * ignitionDiameter_)
                {
                    PV[cellI] = pvValue_;
                }
            }
            Info<< "Ignition complete!"<< endl;
        }
    }
}

template<class ReactionThermo>
Foam::tmp<Foam::fvScalarMatrix>
Foam::combustionModels::InferFlameComb<ReactionThermo>::R(volScalarField& Y) const{
    tmp<fvScalarMatrix> tSu(new fvScalarMatrix(Y, dimMass/dimTime));
    fvScalarMatrix& Su = tSu.ref();
    const label specieI = this->chemistryPtr_->thermo().composition().species()[Y.member()];
    Su += this->chemistryPtr_->RR(specieI);
    return tSu;
}

template<class ReactionThermo>
Foam::tmp<Foam::volScalarField>
Foam::combustionModels::InferFlameComb<ReactionThermo>::Qdot() const{
    return this->chemistryPtr_->Qdot();
}