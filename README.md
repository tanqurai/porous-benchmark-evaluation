# Porous microstructure evaluation

Tools to compare segmented reference and generated porous microstructures. The repository covers the evaluation only: existing volumes go in, metric tables come out.

## Installation

Python 3.11 or 3.12 is needed.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Input formats

Put the samples of each group in one folder, with one file per sample. Volumes are 3D arrays in `.npy` or `.tif` format, stored in z, y, x order, and must already be segmented. All volumes in one run need the same size and the same isotropic voxel size. Super-resolution uses 2D `.png` or `.tif` images with the same file names in every folder. Details are in [docs/input_format.md](docs/input_format.md).

## Quick start

```bash
python task_4_anisotropy/evaluate.py \
    --reference ./reference \
    --generated ./generated \
    --output ./metrics.csv
```

Several generated groups can be compared in one run, and each group can have its own label:

```bash
python task_4_anisotropy/evaluate.py \
    --reference ./reference \
    --generated ./generated_a ./generated_b \
    --name model_a model_b \
    --output ./metrics.csv
```

Without `--name` the folder names are used. Super-resolution also needs `--low-resolution` with the low-resolution inputs.

## Available evaluation tasks

| Task | Use it for | Input |
|---|---|---|
| `task_1_multiscale` | pore structure and connectivity over several length scales | binary volumes |
| `task_2_2d_to_3d` | three-phase volumes reconstructed from 2D images | three-phase volumes |
| `task_3_super_resolution` | super-resolved images | image pairs |
| `task_4_anisotropy` | directional structures | binary volumes |
| `task_5_multiphase` | phase contacts and fragmentation | three-phase volumes |
| `task_6_topology` | connected pore space and pore networks | binary volumes |
| `task_7_large_volume` | long-range structure, network transport and ensemble spread | binary volumes |

## Available metrics

- Morphology: porosity and phase fractions, interface densities, pore diameter, local thickness, local phase entropy, chord lengths, cumulative pore-size function
- Connectivity: components, largest component, percolation, two-point cluster function, geodesic paths
- Topology: Euler characteristic, Betti numbers, persistent homology, skeleton and pore networks
- Spatial correlation: two-point correlation, variogram, autocovariance, lineal path, power spectrum
- Anisotropy: directional transition rates, correlation lengths, intercept lengths, orientation tensors
- Transport: effective diffusivity, tortuosity, formation factor, permeability
- Image quality: PSNR, SSIM, IoU, Dice
- Ensemble: descriptor spread, correlations between descriptors, distance to the nearest reference sample

The definitions are given in the Supplementary Information of the paper.

## Configuration

The settings of each task are in its `config.yaml`, with a short comment for every option. Edit this file or give another one with `--config`. Use the same settings for all groups that you want to compare.

For binary volumes, check that `foreground` selects the pore phase of your data: the default is `zero` in Task 7 and `nonzero` in the other tasks.

## Output format

`--output` is the main table. It has one row for each group and metric:

| Column | Content |
|---|---|
| `group` | `reference` or the label of the generated group. Task 3 also has the interpolation baselines `nearest` and `bicubic` |
| `metric`, `direction` | metric name and axis (x, y, z or empty) |
| `n` | number of samples with a value |
| `mean`, `sd`, `median` | group statistics, `sd` is the sample standard deviation |
| `absolute_error`, `relative_error_pct` | difference between the group mean and the reference mean |
| `wasserstein` | distance between the generated and reference distributions of the sample values |

More tables are saved beside it. For `metrics.csv` these are `metrics_per_sample.csv`, `metrics_curves.csv` and `metrics_curve_errors.csv`. Some tasks add other tables, see [docs/input_format.md](docs/input_format.md).

## Optional dependencies

```bash
pip install -r requirements-optional.txt
```

- PoreSpy is required for finite-difference transport (Tasks 1 and 4), pore-network metrics (Tasks 1, 6 and 7) and local thickness (Task 7).
- OpenPNM is used by the PoreSpy transport solver (Tasks 1 and 4).
- GUDHI is required for the persistent-homology metric of Task 7.

Use `--skip-optional` to calculate the other metrics without these packages.

## Citation

If you use this code, please cite the associated paper: *Benchmarking generative models for porous microstructure reconstruction using physical fidelity metrics*.

## License

The code is released under the [MIT License](LICENSE).
