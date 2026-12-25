# Input and output format

## Input

| Task | Files | Content |
|---|---|---|
| 1, 4, 6, 7 | `.npy`, `.tif` | binary volume with label 0 and one non-zero label |
| 2, 5 | `.npy`, `.tif` | 0 pore, 1 active material, 2 carbon binder |
| 3 | `.png`, `.tif` | 8-bit grey-value images |

**Folders.** All supported files in a folder are evaluated. The file names are free, except for the image pairs of Task 3. Hidden files are ignored. Groups can have different numbers of samples. At least two samples are needed for a standard deviation.

**Axes.** Arrays are stored in z, y, x order, so z is the first array axis and x is the last. Results use the same axis names.

**Labels.** Binary volumes contain a zero label and, when both phases are present, one non-zero label, for example 0 and 1 or 0 and 255. `foreground` in `config.yaml` selects which of these is the evaluated phase: `nonzero` or `zero`. The default is `zero` in Task 7 and `nonzero` in Tasks 1, 4 and 6. Other label pairs have to be relabelled first, and all labels must be finite.

A volume with a single label is evaluated as an empty or a full phase and is not skipped. A phase may also be missing in a three-phase volume. Metrics that are undefined for an empty or full phase are left empty. Set `phases` in `config.yaml` for three-phase volumes, for example `{pore: 0, active: 127, cbd: 255}`. The scripts stop when they find unexpected labels, but they cannot detect inverted phases.

**Size.** All volumes in one run need the same shape. Set `crop` in `config.yaml` to compare central cubes of volumes with different sizes. `max_lag` is reduced automatically to half of the shortest side for small volumes.

**Voxel size.** Voxel or pixel spacing is assumed to be isotropic within each sample, and all groups compared in one run must use the same physical voxel or pixel size. Resample anisotropic data before evaluation.

**Memory.** Radial correlation curves can need a lot of memory for large volumes. Reduce `max_lag` or set `crop` when memory is short.

**Images.** Images are paired by file name without the extension. The low-resolution folder and every generated folder must contain exactly the same names as the reference folder, for example `sample_1.png` and `sample_1.tif`. The script stops when a name is missing or extra. Images are evaluated in the order of the reference names, where 2 comes before 10. A generated image needs the same size as its reference.

**Units.** Lengths are in voxels and permeability is in square voxels. Multiply by the voxel size (or its square) to get physical units.

## Output

The names below are for `--output metrics.csv`.

| File | Tasks | Content |
|---|---|---|
| `metrics.csv` | all | group statistics and errors |
| `metrics_per_sample.csv` | all | one row for each sample |
| `metrics_curves.csv` | all | mean and sample SD of each curve, `r` is the lag, length or bin |
| `metrics_curve_errors.csv` | all except 3 | four error measures between mean curves |
| `metrics_combined_errors.csv` | 2 | sum of phase-fraction errors and mean `relative_l1` error of the same-phase two-point correlations, and nearest-reference distance |
| `metrics_local_active_fraction.csv` | 2 | active fraction in each local block |
| `metrics_orientation_errors.csv` | 4 | principal-direction errors in degrees and Frobenius errors of the mean tensors |
| `metrics_sd_ratios.csv` | 7 | SD ratio of each descriptor |
| `metrics_ensemble.csv` | 7 | median SD ratio, mean correlation difference and the number of values in both, and nearest-reference distance |

Metrics that are undefined for a sample are left empty and are not counted in `n`. An example is the tortuosity of a sample that does not percolate.

Super-resolution metrics are calculated for each image pair, so their values are already errors or quality scores. Nearest-neighbour and bicubic interpolation of the low-resolution images are added as the baseline groups `nearest` and `bicubic`.
