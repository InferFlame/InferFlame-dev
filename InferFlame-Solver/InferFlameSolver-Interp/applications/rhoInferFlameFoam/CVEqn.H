bool solveHe = combModelName.find("NonAdiabatic") != Foam::string::npos;

word HeName;

if (solveHe) {
    radiation->correct();
    HeName = word(combustion->coeffs().lookup("HeName"));
}

wordList volName = mesh.thisDb().lookupClass<volScalarField>().toc();

for (int i = 0; i < volName.size(); i++)
{   
    if (Foam::regExp("^CV[0-9]$").match(volName[i]))
    {
        word tVName = volName[i];
        if (doNormalization && normalizedFieldMapper.found("F") && normalizedFieldMapper["F"] == volName[i])
            tVName = "Zstar";
        if (doNormalization && normalizedFieldMapper.found("W") && normalizedFieldMapper["W"] == volName[i])
            tVName = "w";

        volScalarField& tV = const_cast<volScalarField&>
        (
            mesh.objectRegistry::lookupObject<volScalarField>(tVName)
        );

        fvScalarMatrix tVEqn
        (
            fvm::ddt(rho, tV)
        +   fvm::div(phi, tV)
        -   (
                mesh.foundObject<volScalarField>("SOURCE_" + tVName)
                ?
                fvm::laplacian(thermo.alpha() + turbulence->mut()/Sct, tV) 
                +  mesh.lookupObject<volScalarField>("SOURCE_" + tVName)
                : 
                fvm::laplacian(thermo.alpha() + turbulence->mut()/Sct, tV)
            )
        );

        if (solveHe && HeName == tVName)
        {
            const volScalarField Cpv(mesh.objectRegistry::lookupObject<volScalarField>("cp"));
            const volScalarField T_(mesh.objectRegistry::lookupObject<volScalarField>("T"));
            const volScalarField T3(pow3(T_));

            tVEqn -=
                radiation->Ru()
            - fvm::Sp(4.0*radiation->Rp()*T3/Cpv, tV)
            - radiation->Rp()*T3*(T_ - 4.0*tV/Cpv);
        }
        
        tVEqn.relax();
        tVEqn.solve();

        if (!doNormalization) continue;

        const volScalarField& Z = mesh.objectRegistry::lookupObject<volScalarField>(normalizedFieldMapper["Z"]);

        if (normalizedFieldMapper.found("F") && normalizedFieldMapper["F"] == volName[i])
        {
            volScalarField& F = const_cast<volScalarField&>
            (
                mesh.objectRegistry::lookupObject<volScalarField>(volName[i])
            );
            F = tV / max(SMALL, Z);
        }
        if (normalizedFieldMapper.found("W") && normalizedFieldMapper["W"] == volName[i])
        {
            volScalarField& W = const_cast<volScalarField&>
            (
                mesh.objectRegistry::lookupObject<volScalarField>(volName[i])
            );
            W = tV / max(SMALL, 1.0 - Z);
        }
    }
}

for (int i = 0; i < volName.size(); i++)
{   
   if (Foam::regExp("^varCV[0-9]$").match(volName[i]))
    {
        volScalarField& CVi = const_cast<volScalarField&>
        (
            mesh.objectRegistry::lookupObject<volScalarField>(volName[i].substr(3))
        );
        volScalarField& varCVi = const_cast<volScalarField&>
        (
            mesh.objectRegistry::lookupObject<volScalarField>(volName[i])
        );
        volScalarField sVarCVi(2.0 * rho);
        if (mesh.foundObject<compressible::LESModel>(turbulenceModel::propertiesName))
        {
            const compressible::LESModel& lesModel = 
                mesh.lookupObject<compressible::LESModel>(turbulenceModel::propertiesName);

            sVarCVi *= (2.0 / rho * turbulence->mut() / sqr(lesModel.delta()) * varCVi);
        }
        else
        {
            const dimensionedScalar kSmall("kSmall", turbulence->k()().dimensions(), SMALL);
            sVarCVi *= (turbulence->epsilon() / (turbulence->k() + kSmall) * varCVi);
        }
        fvScalarMatrix varCViEqn
        (

            fvm::ddt(rho, varCVi)
        +   fvm::div(phi, varCVi)
        +   (
                mesh.foundObject<volScalarField>("SOURCE_" + volName[i])
                ?
                -fvm::laplacian(thermo.alpha() + turbulence->mut()/Sct, varCVi) 
                -2.0*(mesh.lookupObject<volScalarField>("YWI") - mesh.lookupObject<volScalarField>("SOURCE_" + volName[i]) * CVi)
                : 
                -fvm::laplacian(thermo.alpha() + turbulence->mut()/Sct, varCVi)
            )
        -   2.0 * turbulence->mut() / Sct * magSqr(fvc::grad(CVi))
        +   sVarCVi
        );
        varCViEqn.relax();
        varCViEqn.solve();

        varCVi.max(0.0);
        varCVi.min(0.25);
    }
}

//Update equivalence ratio and flame index

const std::map<std::string, std::pair<scalar,scalar>> coeffs = {
    {"CO2",  {1.0/44.0100,   1.0/44.0100}},
    {"CH4",  {2.0/16.0431,   0.0}},
    {"CO",   {1.0/28.0106,   0.5/28.0106}},
    {"H2O",  {0.5/18.0153,   0.5/18.0153}},
    {"H2",   {0.5/2.0159,    0.0}},
    {"O2",   {0.0,           1.0/31.9988}}
};

volScalarField numerator
(
    IOobject("numerator", mesh.time().timeName(), mesh),
    mesh,
    dimensionedScalar(dimless, 0.0)
);

volScalarField denominator(numerator);  

forAll(Y, i) {
    const auto& name = Y[i].name();
    if (coeffs.count(name)) {
        const auto& [num, den] = coeffs.at(name);
        numerator += num * Y[i];
        denominator += den * Y[i];
    }
}

equivalence_ratio = numerator / max(dimensionedScalar("small", dimless, 1e-10), denominator);

volVectorField gradFuel(fvc::grad(YFuel));
volVectorField gradO2(fvc::grad(YO2));

dimensionedScalar smallValue("smallValue", gradFuel.dimensions(), SMALL);

volVectorField normGradFuel(gradFuel / max(mag(gradFuel), smallValue));
volVectorField normGradO2(gradO2 / max(mag(gradO2), smallValue));
flameIndex = normGradFuel & normGradO2;
flameIndexHRR = flameIndex * HRR;

// End equivalence ratio and flame index
combustion->correct();
rhoRef = p * psi;

Info << "Field bounds at time " << mesh.time().timeName() << ":" << nl
     << "  U_x: [" << min(U.component(0)).value() << ", " << max(U.component(0)).value() << "]" << nl
     << "  U_y: [" << min(U.component(1)).value() << ", " << max(U.component(1)).value() << "]" << nl
     << "  U_z: [" << min(U.component(2)).value() << ", " << max(U.component(2)).value() << "]" << nl
     << "  T: [" << min(T).value() << ", " << max(T).value() << "]" << nl
     << "  p: [" << min(p).value() << ", " << max(p).value() << "]" << endl;



