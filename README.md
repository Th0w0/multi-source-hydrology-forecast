# Multi-source Hydrology Forecast

Research code for building a basin-level, multi-source dataset for one-day-ahead streamflow forecasting in data-scarce and ungauged basins.

The repository combines observed discharge, precipitation, meteorological reanalysis/forecast products, and static catchment attributes into a common `(grdc_no, date)` dataset. It contains the data-integration pipeline and a research notebook for training an encoder–decoder LSTM prototype.

> **Project status:** research prototype. The pipeline is designed for reproducible experimentation, not yet for operational flood warning.

## Highlights

- Maps GRDC gauging stations to HydroBASINS catchments and reconstructs upstream networks.
- Aggregates precipitation and meteorological forcings over upstream basins.
- Integrates NOAA precipitation, ERA5 reanalysis, TIGGE/ECMWF forecast fields, GRDC discharge, HydroBASINS, and HydroATLAS attributes.
- Validates catchment-area consistency and applies basic physical plausibility checks.
- Supports two data workflows: station-based precipitation and gridded precipitation.
- Includes a 365-day historical context and one-day forecast setup in [`notebooks/training_lstm.ipynb`](notebooks/training_lstm.ipynb).

## Report and main findings

The complete study is available in [`reports/report.pdf`](reports/report.pdf).

The report evaluates a one-day-ahead streamflow forecasting setup using basin-level dynamic forcings and static catchment attributes. Its baseline test results are:

| Setting | RMSE ↓ | Bias ↓ | Pearson *r* ↑ | NSE ↑ |
| --- | ---: | ---: | ---: | ---: |
| Caravan baseline | 1.839 | -0.916 | 0.044 | -1.093 |
| This project | 2.094 | -0.001 | 0.806 | 0.634 |

The ablation study reports that:

- Removing NOAA precipitation increases RMSE by about 5% and reduces NSE by more than 30%.
- Removing static catchment attributes increases RMSE by about 36.3% and reduces NSE by about 49.5%.
- Removing meteorological precipitation `tp` slightly improves the reported baseline, suggesting redundancy or a regime mismatch with the explicit precipitation forcing.

These numbers describe the experiment in the report and should not be interpreted as a universal benchmark across datasets or regions.

## Data sources

| Source | Role |
| --- | --- |
| [GRDC](https://www.bafg.de/GRDC/EN/Home/homepage_node.html) | Daily observed river discharge and station metadata |
| NOAA precipitation products | Gauge and gridded precipitation forcing |
| NASA IMERG | Supplementary precipitation used in the report's gap-filling analysis |
| [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) | Historical meteorological reanalysis |
| TIGGE / ECMWF | Meteorological forecast forcing |
| HydroBASINS | Basin geometry and upstream/downstream topology |
| HydroATLAS | Static hydro-environmental basin attributes |

The raw datasets are not committed to this repository. Obtain access to the project data archive and extract it under `data/` before running the pipeline.

## Repository layout

```text
.
├── data/                         # Local raw/input data; not tracked
├── notebooks/
│   └── training_lstm.ipynb       # Model-training prototype
├── reports/
│   └── report.pdf                # Study report
├── scripts/
│   └── read_hydro.ipynb          # HydroBASINS/HydroATLAS exploration
├── src/
│   ├── run_pipeline.py           # CLI entry point
│   ├── preprocessing/
│   │   ├── data_integration.py   # Main integration pipeline
│   │   └── count_record_grdc.py  # GRDC record utilities
│   └── utils/utils.py            # Parsing, aggregation, validation, logging
├── run_grid_workflow.sh
├── run_station_workflow.sh
└── requirements.txt
```

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The training notebook has additional dependencies, including PyTorch and `neuralhydrology`. Install those separately when reproducing the model experiment; they are intentionally not mixed into the preprocessing environment.

## Input data layout

The pipeline currently reads these paths from `src/preprocessing/data_integration.py`:

```text
data/
├── grdc/                         # GRDC station files
├── precipitation/                # Gridded precipitation NetCDF files
├── precipitation_grid_last/      # Station/gauge precipitation inputs
├── era5_merged/                  # Daily ERA5 files
├── g/                            # TIGGE/GRIB files
├── BasinATLAS_v10_lev08.csv      # HydroATLAS attributes
└── HydroBasin.csv                # HydroBASINS source files/data
```

Large meteorological and hydrological files are intentionally excluded from Git. Check the path constants in `src/preprocessing/data_integration.py` if your local archive uses different names.

## Run the data pipeline

### Station-based precipitation

```bash
python src/run_pipeline.py station \
  --start_date=2019-01-01 \
  --end_date=2024-12-31
```

Or:

```bash
sh run_station_workflow.sh
```

### Gridded precipitation

```bash
python src/run_pipeline.py grid \
  --start_date=2000-01-01 \
  --end_date=2025-12-31
```

Or:

```bash
sh run_grid_workflow.sh
```

The pipeline writes intermediate artifacts under `output/step1` through `output/step4c` and final merged data under `output/final/`. Run logs are also written to `output/`.

## Processing flow

```text
GRDC + HydroBASINS + HydroATLAS
              │
              ▼
      Station-to-basin mapping
              │
              ▼
     Upstream network tracing
              │
              ├── Discharge extraction
              ├── Precipitation aggregation
              ├── ERA5 basin aggregation
              └── TIGGE basin aggregation
              │
              ▼
  Temporal alignment + unit normalization
              │
              ▼
      Unified basin-day dataset
              │
              ▼
     LSTM training / evaluation notebook
```

## Forecasting setup in the notebook

The included notebook prototypes an encoder–decoder LSTM with:

- 365 days of historical context;
- one-day-ahead prediction;
- dynamic inputs: `t2m`, `tp`, `sp`, `ssr`, `str`, and `prcp_NOAA`;
- static inputs: drainage area, elevation, slope, soil fractions, land-cover fractions, aridity, and mean precipitation;
- basin-level train/validation/test separation;
- MSE training loss and RMSE, Bias, Pearson correlation, and NSE evaluation.

The notebook currently contains environment-specific paths such as `/kaggle/input/full-hydro`. Update those paths before running it locally.

## Important limitations

- Raw data access and provenance are not fully automated.
- The training notebook is exploratory and is not exposed as a stable command-line training pipeline.
- Reproducibility would be improved by pinning dependency versions, saving normalization statistics, and exporting model checkpoints/configuration.
- The report focuses on South America and a one-day lead time; results should not be generalized to other domains without re-evaluation.
- The current repository does not include a deployed inference service, monitoring, uncertainty estimates, or operational warning thresholds.

## Suggested next steps

1. Add a `data/README.md` describing exact download locations, file naming, licensing, and checksums.
2. Pin dependencies in `requirements-lock.txt` or migrate to `pyproject.toml`.
3. Move notebook constants into a versioned YAML/TOML configuration.
4. Add a small public smoke-test fixture so the pipeline can run without the private/raw archive.
5. Add unit tests for GRDC parsing, date filtering, missing-value handling, upstream tracing, and physical bounds.
6. Add a CI workflow for import checks, linting, and the smoke test.
7. Export a machine-readable results table and model configuration alongside the report.
8. Add `CITATION.cff`, an explicit license, and a changelog before presenting the repository as a reusable research package.

## Citation

For the current study, cite the report in [`reports/report.pdf`](reports/report.pdf) and the repository:

```bibtex
@misc{multi_source_hydrology_forecast,
  title  = {Multi-source Hydrology Forecast},
  author = {Ho Bao Thu and collaborators},
  year   = {2026},
  url    = {https://github.com/Th0w0/multi-source-hydrology-forecast}
}
```

## License

No license file is currently present. Add a license before redistributing the code or datasets.
