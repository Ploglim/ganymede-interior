# Model 3: PlanetProfile runs (Ganymede)

Inputs, logs and outputs of the PlanetProfile runs used for model 3 (M3) and the model comparison (`../comparison.py`).

- PlanetProfile 3.1.2 (https://github.com/vancesteven/PlanetProfile), Python 3.11, matplotlib < 3.9.
- To rerun: copy `PPGanymede.py` into `<PlanetProfile working folder>/Ganymede/`, set the inputs of the run (table below), and run from the working folder:
  `python -m PlanetProfile.Main Ganymede > log_runX.txt 2>&1`

## Files
- `PPGanymede_original.txt`: the default PlanetProfile Ganymede configuration (reference, run 1).
- `PPGanymede.py`: the configuration used for runs 2-4. As stored, it holds the settings of **run 4**.
- `log_run*.txt`: console output of each run.
- `GanymedeProfile_*.txt`: radial profiles (82 header lines, then one row per layer from the surface down; columns P [MPa], T [K], r [m], phase ID, rho [kg/m^3], ..., g [m/s^2]). Phase IDs: 1 ice Ih, 0 ocean, 5 ice V, 6 ice VI, 50 silicate, 100 core.
- `*_mantleCore.txt`: all rock/core radius pairs accepted within C/MR^2 +/- 1 sigma.

## Inputs per run
Changes common to runs 2-4, relative to `PPGanymede_original.txt`:

| Input | Default | Runs 2-4 | Source |
|---|---|---|---|
| `Bulk.M_kg` | 1.4819e23 | 1.48148e23 | JPL JUP365 GM, CODATA 2018 G |
| `Bulk.Cmeasured`, `Cuncertainty` | 0.3115, 0.0028 | 0.3161, 0.0040 | Gomez Casajus et al. (2022) |
| `Bulk.Tb_K` | 258.86 | 265 | Vance et al. (2018), Table 5 |
| `Core.wFe_ppt` | 800 | 900 (Fe-10 wt% S) | Kronrod & Kuskov (2006) |

| Run | `Do.CONSTANT_INNER_DENSITY` | `Sil.rhoSilWithCore_kgm3` | `Core.rhoFe_kgm3` | `Core.xFeS` | Output file (`GanymedeProfile_PureH2O_Tb265K...`) |
|---|---|---|---|---|---|
| 2 | off (line commented out): mantle and core from PlanetProfile's EoS tables | - | - | - | `.txt` |
| 3a | True | 3250 (M1 min) | 7203 (M1) | 0 | `_ConstantInnerRho_Fe7203.00_..._Sil3250.00kgm3.txt` |
| 3b | True | 3325 (M1 mean) | 7203 | 0 | `..._Fe7203.00_..._Sil3325.00kgm3.txt` |
| 3c | True | 3400 (M1 max) | 7203 | 0 | `..._Fe7203.00_..._Sil3400.00kgm3.txt` |
| 4 | True | 3325 | 5860 (M2 in-situ mean core density) | 0 | `..._Fe5860.00_..._Sil3325.00kgm3.txt` |

`xFeS = 0` makes the core density used to find the layer sizes equal to the density used to build the profile (`rhoFe_kgm3`).

## Notes on using the outputs
- Constant-density runs (3a-4): the layer sizes, densities and C/MR^2 are valid, but PlanetProfile's g and p in the mantle and core are not (g increases with depth). `../comparison.py` recomputes g and p from the density profile with our own integrator (`functions.compute_profile`). The core temperature is NaN in this mode.
- Mantle and core temperatures in all runs (about 400 K at the centre) are set by conducting the ice shell's heat flux downward from the seafloor; there is no input for the deep temperature. See the report for the discussion.
