# Nonlocal Magnetic Regulation of Energy Release in Black Hole Coronae

Core simulation extensions, problem generators, diagnostic modules, and figure scripts accompanying:

> **Nonlocal magnetic regulation of energy release in black hole coronae**

## Repository Layout

- `athena_2d_resistive/` — Custom covariant resistive GRMHD extensions for **Athena++** (White, Stone & Gammie 2016; Stone et al. 2020):
  - `field_diffusion/`: IMEX ARS(2,2,2) electric-field evolution, covariant conduction-current projection, smooth total-inertia and density resistivity gates, and charge conservation.
  - `hydro/`: Covariant electromagnetic-fluid exchange geometry and conservation audit helpers.
  - `pgen/gr_ohmic_m87.cpp`: 2D Kerr-Schild Fishbone-Moncrief torus setup, localized resistivity pulse probes, switch-off replay controls, and regional heating history diagnostics.
  - `pgen/pline_harris.cpp`: Resolved 2D Minkowski Harris-sheet tearing control with remote Alfvénic wave-packet seeding.
- `kharma_3d_ohmic/` — Standalone C++ / Kokkos modules for **KHARMA** (Prather 2025):
  - Localized current-sheet magnetic diffusion and Ohmic heating closure (`ideal_ohmic_point.hpp`, `ideal_ohmic_stencil.hpp`, `native_ohmic_readout.hpp`, `staggered_ohmic_flux.hpp`, `ohmic_transport.*`).
  - Divergence-free constrained-transport edge-EMF drive and regional heating histories (`geometry_*.hpp/.cpp`, `regional_history.hpp`).
- `analysis/` — Core Python modules for FMKS metric & conduction-current evaluation, divergence-free face-CT perturbation seeding, threshold-margin censuses, exact $\Delta q = \bar{\eta}\Delta(j_\perp^2) + \overline{j_\perp^2}\Delta\eta$ decomposition, and 3D characteristic / displacement audits.
- `figures/` — Publication figure scripts (`make_fig1.py`–`make_fig4.py`). Set `DATA_ROOT` (and optionally `FIGURE_CACHE`) to point to derived history/slice products.

## Upstream Dependencies

This repository contains only our paper-specific extensions and analysis code rather than full copies of upstream codes:

- **Athena++**: https://github.com/PrincetonUniversity/athena
- **KHARMA**: https://github.com/AFD-Illinois/kharma
- Python 3 with `numpy`, `scipy`, `h5py`, and `matplotlib`.

## Data Availability

Because the full raw 2D and 3D GRMHD simulation snapshots occupy multiple terabytes, raw datasets are not hosted in this repository. Reduced diagnostic time series and derived products supporting the figures and tables are available from the corresponding author upon reasonable request.

## License and Attribution

This repository is released under the **BSD 3-Clause License** (see `LICENSE` and `NOTICE`) to remain fully compatible with the upstream BSD 3-Clause licenses of **Athena++** and **KHARMA**. Derivative extensions in `athena_2d_resistive/` retain all upstream Athena++ copyright notices and disclaimers (`athena_2d_resistive/LICENSE-ATHENA`), and KHARMA interface notices are preserved in `kharma_3d_ohmic/LICENSE-KHARMA`.
