# BNT–KNN–xSBCT: descriptor regression and retrospective search

Python workflows and input data for descriptor-based regression and retrospective Gaussian-process expected hypervolume improvement (GP–EHVI) search in BNT–KNN–xSBCT dielectric ceramics. The regression workflow models recoverable energy density (`Wrec`) and energy-storage efficiency (`eta`); the search benchmark compares strategies for recovering the optimum within an existing measured composition pool.

This public repository contains the current reproducibility package, including the input workbook, archived reference results, and verification records. Earlier workflow versions remain in Git history. See [CHANGELOG.md](CHANGELOG.md) for packaging changes and corrected statistical labels.

## Workflow overview

![Workflow showing the shared input workbook, descriptor regression, and retrospective search](docs/assets/analysis_workflow.svg)

The workbook feeds two complementary analyses: descriptor regression compares predictive models for `Wrec` and `eta`, while retrospective search compares how quickly three strategies recover the target composition from existing measurements.

## Quick start

Run the following from the repository root with **Python 3.12**. Create a virtual environment and activate it using the command for your platform:

```bash
python -m venv .venv
```

```bash
# Linux/macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the complete tested dependency set, check the inputs, and run the analyses:

```bash
python -m pip install -r environment/requirements.lock.txt
python code/reproduce.py check --output results/check
python -m unittest discover -s tests -v
python code/reproduce.py smoke --output results/smoke
python code/reproduce.py paper --output results/paper
```

The final command recomputes both descriptor-model analyses and **100 paired repeats for each of three search strategies**, with a total budget of 30 queries per repeat. The commands above use separate output directories to keep quick checks and full results distinct. Use a new output directory when retaining results from another run; existing files can be overwritten when a directory is reused. The input workbook and archived reference files are read-only inputs to the workflow.

No account, API key, remote model, or internet connection is required at runtime after installing dependencies. `environment/requirements.txt` lists the six pinned primary scientific dependencies; `environment/requirements.lock.txt` also pins their transitive dependencies and is used by the Docker recipe. On Linux, `bash code/run` invokes the same full `paper` analysis and writes to the default `results/` directory.

## Commands and outputs

All modes use `python code/reproduce.py MODE --output PATH`.

| Mode | Calculation | Main output |
| --- | --- | --- |
| `check` | Verify input/reference hashes, row counts, target grid, and recomputed descriptors. | `input_check.json`, `descriptor_check.csv` |
| `smoke` | Quick check: two CV folds, two search repeats per strategy, five queries, and 64 acquisition samples. | `SMOKE_descriptor_model/`, `B_retrospective_101pool/`, `SMOKE_ONLY.txt` |
| `paper` | Both descriptor analyses and the full 100-repeat, 30-query search benchmark with 1,000 acquisition samples. | `A_descriptor_models_v2/`, `B_retrospective_101pool/` |
| `descriptors` | Descriptor regression only; `--controls` additionally runs the optional control comparisons. | `A_descriptor_models_v2/` |
| `retrospective` | Search benchmark only; defaults are 100 repeats, 30 queries, and 1,000 acquisition samples. | `B_retrospective_101pool/` |
| `figures` | Replot archived search histories without refitting models. | `ARCHIVED_figure1f/` |
| `exploratory` | Optional composition proposals under an assumed extension beyond the measured line. | `C_EXPLORATORY_UNVALIDATED/` |

For a shorter search check using the same budget and Monte Carlo count as the corresponding archived runs:

```bash
python code/reproduce.py retrospective --repeats 2 --output results/retrospective_check
```

Use `--repeats`, `--budget`, and `--mc-samples` to configure **`retrospective` mode**. The `paper` and `smoke` modes use the fixed settings in the table. Non-default retrospective settings do not reproduce the full 100-repeat statistic. Smoke outputs are execution checks, not full analysis results.

## Data and analysis scope

The input workbook, `data/ML-4-数据收集.xlsx`, contains **148 raw rows**. The existing efficiency criterion (`eta >= 50%`) leaves **147 modeling rows**, including all **101 target-system rows**. These 101 compositions span `x = 0.05–0.25` in increments of 0.002 at fixed parent fraction `y = 0.30`. The target-system rows are included in the combined dataset.

### Descriptor regression

The workflow compares random forest (RF), decision tree (DT), gradient boosting (GB), extra trees (ET), AdaBoost, support vector regression (SVR), and ridge regression using repeated 10-fold cross-validation with five repeats.

| Scope | Modeling rows | Features used for training | Selected model for `Wrec` | Selected model for `eta` |
| --- | ---: | ---: | --- | --- |
| Combined dataset (`all_data`) | 147 | 10 | RF | RF |
| Target-system subset (`main_system`) | 101 | 7 | GB | ET |

Model selection uses the mean CV test MAE. The target-system analysis reuses the features selected from the combined dataset after excluding three occupancy fractions. Physical feature names in the exported feature lists identify the actual predictors. Features are selected from the combined dataset before repeated cross-validation. See [workflow and statistical interpretation](docs/workflow.md) for preprocessing, metrics, and model details.

### Retrospective search

The benchmark simulates sequential revelation of existing measurements in the 101-composition pool. GP–EHVI, a fixed coarse-to-fine grid scan, and uniform random sampling share the same three initial compositions in each repeat. The 30-query budget includes those initial three. The GP search is a separate analysis from the descriptor regressors.

The primary metric is the fraction of repeats that have queried `x = 0.16` by a given query count. This target is identified retrospectively from the complete measured pool. GP–EHVI fits its models using only the observations revealed during each repeat. The default `paper` run includes descriptor regression and retrospective search; optional off-line proposals have their own `exploratory` entry point.

## Reference recovery results

![Target-recovery curves and recovery rates compared at 10 and 30 queries](docs/assets/recovery_benchmark.svg)

**Left:** recovery of `x = 0.16` across the query budget. **Right:** the three strategies compared at the same query counts. Both panels use the [archived numerical results](verification/2026-10-14/figure1f_recovery_values.csv); each query count includes the initial three compositions.

The archived histories and the full local recomputation give the following values for Fig. 1f:

| Strategy | Recovery after 10 queries | Recovery after 30 queries | Median queries, all 100 repeats |
| --- | ---: | ---: | ---: |
| GP–EHVI | 57% | 100% | 10 |
| Grid scan | 5% | 100% | 20 |
| Random | 11% | 36% | Not reached within 30 |

All counts include the initial three compositions. GP–EHVI reaches 100% by query 17; the specified grid scan reaches 100% by query 20. The grid baseline follows a fixed order rather than adapting to observed performance. The random strategy's conditional median of 15 among its 36 successful repeats is not the median for all 100 repeats. The 57% and 36% values refer to different query budgets and are not an equal-budget comparison.

`data/reference/` contains archived output CSVs, with hashes recorded in `data/MANIFEST.json`. Fresh calculations are written to the chosen output directory. Use `recovery_summary.csv` for explicitly labeled all-repeat and successful-repeat-only medians; older archived summaries retain historical labels.

## Reproducibility

A local check of [source commit `e3d6701`](https://github.com/redace-cold/material_network/tree/e3d6701d4e6eff4580355420a26bd223c24ea2d7) on **2026-11-30**, using Windows, Python 3.12.14, and the complete lock file, passed input validation, all four unit tests, the smoke run, and the combined `paper` run. The full run completed in approximately five minutes on the verification machine; runtime depends on hardware. All 300 complete search sequences and both recorded hit-time fields matched the archived histories. The selected features, selected-model tables, and model-comparison tables matched the corresponding [2026-10-14 verification outputs](verification/2026-10-14/).

Environment details and archived-score comparisons are documented in the [validation record](docs/validation.md) and [recorded comparison](verification/2026-10-14/comparison.json). See [workflow details](docs/workflow.md) and [figure mapping](docs/manuscript_alignment.md) for the relationship between the analysis outputs and manuscript figures.

## Repository guide

| Path | Contents |
| --- | --- |
| `code/` | Entry point, descriptor calculations, regression, retrospective search, and plotting. |
| `data/` | Input workbook, file-hash manifest, and archived reference CSVs. |
| `environment/` | Primary and full dependency lists and the Docker recipe. |
| `tests/` | Reproducibility and input-validation tests. |
| `verification/2026-10-14/` | Saved verification outputs and comparisons. |
| `docs/` | Workflow details, validation records, figure mapping, and explanatory figures in `assets/`. |

Additional [Code Ocean setup notes](docs/code_ocean.md) are retained as documentation of the earlier submission workflow.

## License

This repository currently has no `LICENSE` file specifying license terms for the code or input data. The rights holders need to specify those terms; this README does not assign a license.
