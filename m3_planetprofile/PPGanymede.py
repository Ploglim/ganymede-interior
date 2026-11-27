"""
PPGanymede
Contains all body-specific parameters and information for PlanetProfile models of this body.
Import as a module and access information assigned to the attributes of the Planet struct.
Note that this file expects to be imported from the directory above.
"""
import numpy as np
from PlanetProfile.Utilities.defineStructs import PlanetStruct, Constants

Planet = PlanetStruct('Ganymede')

""" Bulk planetary settings """
Planet.Bulk.R_m = 2631.2e3  # Value from mean radius in Archinal et al. (2018): https://doi.org/10.1007/s10569-017-9805-5
Planet.Bulk.M_kg = 1.48148e23    # JPL JUP365 GM, CODATA 2018 G [CHANGED]
Planet.Bulk.Tsurf_K = 110
Planet.Bulk.Psurf_MPa = 0.0
Planet.Bulk.Cmeasured = 0.3161   # Gomez Casajus et al. (2022) [CHANGED]
Planet.Bulk.Cuncertainty = 0.0040  # [CHANGED]
Planet.Bulk.Tb_K = 265  # Vance et al. (2018) Table 5, middle case [CHANGED]

""" Layer step settings """
Planet.Steps.nIceI = 200
Planet.Steps.nSilMax = 300
Planet.Steps.nCore = 10
Planet.Steps.iSilStart = Planet.Steps.nIceI

""" Hydrosphere assumptions/settings """
Planet.Ocean.comp = 'PureH2O'
Planet.Ocean.wOcean_ppt = 0
Planet.Ocean.deltaP = 4.0
Planet.Ocean.deltaT = 0.5
Planet.Ocean.phaseType = 'lookup'
Planet.Ocean.PHydroMax_MPa = 2000.0
Planet.Ocean.THydroMax_K = 350.0

""" Silicate Mantle """
Planet.Sil.Qrad_Wkg = 5.33e-14
Planet.Sil.Htidal_Wm3 = 1e-18
# Rock porosity
Planet.Do.POROUS_ROCK = False
# Mantle equation of state model
Planet.Sil.mantleEOS = 'CM_hydrous_differentiated_Ganymede_Core080Fe020S_excluding_fluid_properties.tab'
Planet.Sil.rhoSilWithCore_kgm3 = 3325.0  # constant mantle density: 3250 / 3325 / 3400 = runs 3a / 3b / 3c (M1 min / mean / max); 3325 = run 4 [CHANGED]

""" Core assumptions """
Planet.Do.Fe_CORE = True
Planet.Do.CONSTANT_INNER_DENSITY = True   # commented out for run 2 (EoS mantle); True for runs 3a-c and 4 [ADDED LINE]
Planet.Core.rhoFe_kgm3 = 5860.0  # # constant core density: 7203 = runs 3a-c (M1; Vance et al. 2018, Table 5); 5860 = run 4 (M2 in-situ mean) [CHANGED]
Planet.Core.rhoFeS_kgm3 = 5150.0
Planet.Core.rhoPoFeFCC = 5455.0
Planet.Core.QScore = 1e4
Planet.Core.coreEOS = 'Fe-S_3D_EOS.mat'
Planet.Core.wFe_ppt = 900  # Fe-10 wt% S (Kronrod & Kuskov 2006) [CHANGED]

Planet.Core.xFeSmeteoritic = 0.0405
Planet.Core.xFeS = 0  # so the size-finding and profile densities are both rhoFe_kgm3 [CHANGED]
Planet.Core.xFeCore = 0.0279
Planet.Core.xH2O = 0.0035

""" Seismic properties of solids """
Planet.Seismic.lowQDiv = 1.0

""" Magnetic induction """
Planet.Bulk.J2 = 127.27e-6  # J2 and C22 values from Anderson et al. (1996): https://doi.org/10.1038/384541a0
Planet.Bulk.C22 = 38.18e-6
Planet.Magnetic.ionosBounds_m = 100e3
Planet.Magnetic.sigmaIonosPedersen_Sm = 30/100e3
