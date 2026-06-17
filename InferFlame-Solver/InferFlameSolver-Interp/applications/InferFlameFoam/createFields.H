#include "createRDeltaT.H"

Info<< "Reading thermophysical properties\n" << endl;
autoPtr<psiReactionThermo> pThermo(psiReactionThermo::New(mesh));
psiReactionThermo& thermo = pThermo();
thermo.validate(args.executable(), "h", "e");

basicSpecieMixture& composition = thermo.composition();
PtrList<volScalarField>& Y = composition.Y();

const word inertSpecie(thermo.lookup("inertSpecie"));
if (!composition.species().found(inertSpecie))
{
    FatalIOErrorIn(args.executable().c_str(), thermo)
        << "Inert specie " << inertSpecie << " not found in available species "
        << composition.species() << exit(FatalIOError);
}

volScalarField rho
(
    IOobject
    (
        "rho",
        runTime.timeName(),
        mesh
    ),
    thermo.rho()
);

volScalarField rho__
(
    IOobject
    (
        "rho__",
        runTime.timeName(),
        mesh,
        IOobject::NO_READ,
        IOobject::AUTO_WRITE
    ),
    mesh,
    dimensionedScalar
    (
        "rho__",
        dimDensity,
        1.0
    )
);

Info<< "Reading field U\n" << endl;
volVectorField U
(
    IOobject
    (
        "U",
        runTime.timeName(),
        mesh,
        IOobject::MUST_READ,
        IOobject::AUTO_WRITE
    ),
    mesh
);

volScalarField& p = thermo.p();

#include "compressibleCreatePhi.H"

pressureControl pressureControl(p, rho, pimple.dict(), false);

mesh.setFluxRequired(p.name());

Info << "Creating turbulence model.\n" << nl;
autoPtr<compressible::turbulenceModel> turbulence
(
    compressible::turbulenceModel::New
    (
        rho,
        U,
        phi,
        thermo
    )
);



Info<< "Creating reaction model\n" << endl;
autoPtr<CombustionModel<psiReactionThermo>> reaction
(
    CombustionModel<psiReactionThermo>::New(thermo, turbulence())
);

auto &combustion = reaction;

const word combModelName(mesh.objectRegistry::lookupObject<IOdictionary>("combustionProperties").lookup("combustionModel"));
Info << "Combustion Model Name is confirmed as "<< combModelName << endl;

HashTable<word, word> normalizedFieldMapper;
Switch doNormalization("off");

if(combModelName.find("InferFlameComb") != Foam::string::npos)
{
    combustion->correct();
        
    if(combustion->coeffs().found("normalization") && combustion->coeffs().isDict("normalization"))
    {
        auto myDict = combustion->coeffs().subDict("normalization");
        forAllConstIter(dictionary, myDict, iter)
        {
            const word& key = iter().keyword();
            const word& value = iter().stream();
            normalizedFieldMapper.insert(key, value);
            Info << "Normalization Key: " << key << ", Normalization Value: " << value << endl;
        }

        if (normalizedFieldMapper.size() == 2 && normalizedFieldMapper.found("Z")
        && (normalizedFieldMapper.found("F") || normalizedFieldMapper.found("W")))
        {
            doNormalization = "on";
            const volScalarField& Z =
                mesh.objectRegistry::lookupObject<volScalarField>(normalizedFieldMapper["Z"]);
            new volScalarField 
            (
                IOobject
                (
                    normalizedFieldMapper.found("F") ? "Zstar" : "w",
                    runTime.timeName(),
                    mesh,
                    IOobject::READ_IF_PRESENT,
                    IOobject::AUTO_WRITE
                ),
                normalizedFieldMapper.found("F")
            ?   Z * mesh.objectRegistry::lookupObject<volScalarField>(normalizedFieldMapper["F"]) 
            :   (1.0 - Z) * mesh.objectRegistry::lookupObject<volScalarField>(normalizedFieldMapper["W"])
            );
        }

    }
}

combustion->correct();
rho = thermo.rho();

Info<< "Creating field dpdt\n" << endl;
volScalarField dpdt
(
    IOobject
    (
        "dpdt",
        runTime.timeName(),
        mesh
    ),
    mesh,
    dimensionedScalar(p.dimensions()/dimTime, 0)
);

Info<< "Creating field kinetic energy K\n" << endl;
volScalarField K("K", 0.5*magSqr(U));


multivariateSurfaceInterpolationScheme<scalar>::fieldTable fields;

forAll(Y, i)
{
    fields.add(Y[i]);
}
fields.add(thermo.he());

#include "createMRF.H"
#include "createFvOptions.H"
#include "createRadiationModel.H"

const scalar Sct = combustion->lookupOrDefault("Sct", 0.7);

const scalar Prt = combustion->lookupOrDefault("Prt", 0.85);

volScalarField equivalence_ratio
(
    IOobject
    (
        "equivalence_ratio",
        runTime.timeName(),
        mesh,
        IOobject::READ_IF_PRESENT,
        IOobject::AUTO_WRITE
    ),
    mesh,
    dimensionedScalar(dimensionSet(0,0,0,0,0,0,0), 0.0)
);

volScalarField flameIndex
(
    IOobject
    (
        "flameIndex",
        runTime.timeName(),
        mesh,
        IOobject::READ_IF_PRESENT,
        IOobject::AUTO_WRITE
    ),
    mesh,
    dimensionedScalar(dimensionSet(0,0,0,0,0,0,0), 0.0)
);

volScalarField flameIndexHRR
(
    IOobject
    (
        "flameIndexHRR",
        runTime.timeName(),
        mesh,
        IOobject::READ_IF_PRESENT,
        IOobject::AUTO_WRITE
    ),
    mesh,
    dimensionedScalar(dimensionSet(0,0,0,0,0,0,0), 0.0)
);

word fuel = combustion->coeffs().lookupOrDefault<word>("fuel", "H2");

volScalarField& YFuel = const_cast<volScalarField&>(mesh.lookupObject<volScalarField>(fuel));
volScalarField& YO2 = const_cast<volScalarField&>(mesh.lookupObject<volScalarField>("O2"));
volScalarField& HRR = const_cast<volScalarField&>(mesh.lookupObject<volScalarField>("HRR"));
