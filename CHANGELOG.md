# Changelog

## Unreleased

- Reuse resolved mesh addressing files during parallel dataset export.
- Read bounded headers and reduce copies when decoding binary fields.
- Reuse the root boundary map when staging decomposed cases for OpenFOAM.com reconstruction.

## 0.1.1 - 2026-11-03

- Replace Onsaemiro with Hedgehogs for progress reporting, preserving the final display in terminals and notebooks.
- Include explicitly selected time zero when reconstructing into a new destination.
- Export a uniform first field from reconstructed cases using the mesh to determine the cell count.
- Add installation and case-to-dataset guides and consolidate the API reference.

## 0.1.0 - 2026-09-27

- Reconstruct decomposed OpenFOAM.com and OpenFOAM Foundation cases from Python or the command line.
- Export reconstructed and decomposed fields into Cartesian datasets without requiring permanent reconstruction.
- Compute declared combustion fields, package HDF5 datasets, and compile snapshot series.
- Filter and downsample DNS datasets with Reynolds, Favre, variance, and SGS reductions.
- Run the supported OpenFOAM and stored-data post-processing operations through one API.
