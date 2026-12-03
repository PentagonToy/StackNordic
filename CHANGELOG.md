# Changelog

## 0.1.3

- Import Cartesian HDF5 snapshots with explicit field and coordinate mappings through `Dataset.import_hdf5()`.
- Organise the Python API reference by task and document return types alongside the corresponding workflows.
- Require Hedgehogs 0.1.1 or later for progress displays.

## 0.1.2 - 2026-11-30

- Select `foamPostProcess` or `postProcess` from the active OpenFOAM runtime for case operations and gradient export.
- Parallelise Cantera reaction rates in `Dataset.compute()` across snapshots and, for ideal-gas mechanisms, cell ranges. Automatic worker selection accounts for available work, CPUs and estimated memory.
- Preserve individual component precision and keep previously published data when a derived-field write fails.
- Use consistent Favre weighting in variance and SGS stress.
- Reject incomplete grouped-collated times and destinations that would replace input data. Validate grid coordinates before compiling snapshots into one HDF5 series.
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
