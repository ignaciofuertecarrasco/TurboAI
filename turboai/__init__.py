"""CFD-based machine learning for turbine cascade aerodynamics (VKI LS-89).

Sub-packages:
    geometry   blade profile extraction and parametric shape family
    mesh       gmsh periodic cascade mesher
    cfd        OpenFOAM case set-up and runs
    post       post-processing of CFD results
    dataset    sampling plans and CFD campaigns
    ml         surrogate models, graph network, optimisation and inverse design
"""
__version__ = "1.0.0"
