<div align="center">

# Multi-source Hydrology Forecast

**Multi-source dataset construction and one-day-ahead streamflow prediction for ungauged basins**

[Overview](#overview) · [Data](#multi-source-data-inventory) · [Pipeline](#run-the-data-pipeline) · [Model setup](#forecasting-setup-in-the-notebook) · [Results](#main-findings) · [Limitations](#important-limitations)

</div>

## Overview

This project builds a transferable, one-day-ahead streamflow forecasting workflow for ungauged basins in South America. It combines GRDC discharge, NOAA precipitation, ERA5 historical weather, TIGGE forecasts, HydroBASINS drainage topology, and HydroATLAS catchment attributes into a unified basin-day dataset. An encoder–decoder LSTM uses 365 days of historical forcing and the next day's weather forecast to predict daily discharge, with entire basins held out for validation and testing.

The repository contains the data-integration pipeline, station-based and gridded precipitation workflows, and the model-training notebook. Raw source data are not included, so reproducing the workflow requires separate access to the hydrological and meteorological datasets.

For the complete methodology, experiments, and discussion, see [`reports/report.pdf`](reports/report.pdf).

## Multi-source data inventory

| Source | Information used | Role in the study |
| --- | --- | --- |
| [GRDC](https://www.bafg.de/GRDC/EN/Home/homepage_node.html) | Daily discharge, station identifier, observation date, coordinates, and reported catchment area | Ground-truth discharge and the station anchor used to identify the corresponding basin |
| NOAA gauge precipitation | Station-wise daily precipitation records | Coverage and gap-filling analysis; excluded from the model because 39 of 52 GRDC stations lack colocated rain gauges |
| NOAA gridded precipitation | Daily gridded rainfall with complete study-region coverage | Area-weighted precipitation over each station's complete upstream drainage area |
| NASA IMERG | Satellite precipitation estimates on a continuous grid | Supplementary source for evaluating and filling gaps in NOAA gauge precipitation |
| [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) | Reanalysis fields for `t2m`, `tp`, `sp`, `ssr`, and `str` | Basin-aggregated historical meteorological forcing |
| TIGGE | Ensemble forecasts for the same five meteorological variables | Basin-aggregated forecast meteorological forcing |
| HydroBASINS | Hierarchical basin boundaries and drainage topology | Station-to-basin mapping, upstream-network reconstruction, and spatial aggregation |
| HydroATLAS | Topography, geology, soil, land cover, climate indices, and upstream descriptors | Static basin conditioning |

The pipeline harmonizes the selected inputs by station, basin, date, spatial support, and physical units. Its final table contains dynamic forcings, static catchment attributes, and observed discharge under the common key `(grdc_no, date)`. GRDC discharge is the supervised target—not an input to the encoder or decoder—so the model can be evaluated on basins whose discharge history is unavailable at inference time.

## Main findings

The model was evaluated on held-out basins to measure how well it transfers to catchments that were not seen during training. The table below compares the one-day-ahead predictions from this project with the Caravan baseline. Lower RMSE indicates smaller prediction errors, bias closer to zero indicates less systematic over- or underprediction, and higher Pearson correlation and NSE indicate that the predictions follow the observed streamflow dynamics more closely. Although this project has a higher RMSE than the baseline, it achieves near-zero bias and substantially stronger correlation and NSE.

| Setting | RMSE ↓ | Bias (closer to 0) | Pearson *r* ↑ | NSE ↑ |
| --- | ---: | ---: | ---: | ---: |
| Caravan baseline | 1.839 | -0.916 | 0.044 | -1.093 |
| This project | 2.094 | -0.001 | 0.806 | 0.634 |

An ablation experiment was then used to estimate how much each input group contributes to the forecast. Starting from the full model, one source of information was removed at a time while the remaining setup was kept unchanged. Comparing each reduced model with the all-input configuration shows whether the removed input provides useful information or overlaps with other features.

| Inputs | RMSE ↓ | Bias (closer to 0) | Pearson *r* ↑ | NSE ↑ |
| --- | ---: | ---: | ---: | ---: |
| All inputs | 2.094 | -0.001 | 0.806 | 0.634 |
| Without ERA5 precipitation `tp` | 2.025 | -0.173 | 0.830 | 0.658 |
| Without NOAA precipitation | 2.899 | -0.421 | 0.775 | 0.597 |
| Without static attributes | 2.853 | 0.925 | 0.784 | 0.320 |

Removing NOAA precipitation increases RMSE by about **38.4%** and reduces NSE by about **5.8%**, showing that it contributes useful rainfall information. Removing static catchment attributes increases RMSE by about **36.2%** and reduces NSE by about **49.5%**, indicating that basin characteristics are especially important when forecasting unseen catchments. By contrast, removing ERA5 precipitation (`tp`) slightly improves RMSE, correlation, and NSE, suggesting that it may be redundant with NOAA precipitation or inconsistent with the forecast-input regime.

These numbers describe this experiment and should not be interpreted as a universal benchmark across datasets or regions.

## Workflow and data insights

### 1. Data-integration pipeline

The pipeline gathers information from source-specific file formats and converts it to a common spatial and temporal unit: one daily record per GRDC station and its complete upstream drainage area. GRDC text files provide station coordinates, reported catchment area, and observed discharge; HydroBASINS and HydroATLAS provide basin polygons, river connectivity, and static catchment properties; NOAA precipitation is read from station CSV or gridded NetCDF files; and ERA5 and TIGGE meteorological fields are read from NetCDF and GRIB files with `xarray` and `cfgrib`.

Integration proceeds in four main stages:

1. **Locate each gauge.** A point-in-polygon spatial join assigns every GRDC station to a HydroATLAS basin. If a station lies on a shared boundary and matches multiple polygons, the smallest candidate upstream area is selected. The mapped basin area is checked against the catchment area reported by GRDC.
2. **Reconstruct the drainage area.** HydroBASINS `NEXT_DOWN` links are reversed into a river-network graph. A loop-safe depth-first search then traces every sub-basin upstream of the gauge, and the summed sub-basin area is compared with HydroATLAS upstream area as a topology check.
3. **Aggregate source data.** Polygon masks extract gridded NOAA, ERA5, and TIGGE values for each sub-basin. Daily forcing values and HydroATLAS attributes are then combined across the full upstream network using sub-basin area as the weight. The station-based precipitation workflow first averages available gauges within each sub-basin before applying the same upstream weighting.
4. **Align and validate records.** Discharge, precipitation, historical forcing, forecast forcing, and static attributes are joined on `(grdc_no, date)`. The pipeline retains common station-days, normalizes units, applies physical-range checks, and writes intermediate outputs for each stage before producing the final modeling table.

<p align="center">
  <img src="assets/report-figures/pipeline.png" alt="Flowchart of the multi-source data-integration pipeline" width="920">
</p>

### 2. Exploratory analysis of hydrological memory

An exploratory temporal analysis was performed on the discharge series to determine how much information about current river conditions is retained from previous days. The autocorrelation function (ACF) measures this dependence across lags of up to 400 days, making it possible to assess whether streamflow behaves as a short-lived response to recent weather or reflects longer basin-memory processes such as seasonal storage, soil moisture, and groundwater release.

The analysis shows that discharge autocorrelation decays slowly rather than disappearing after a short lag. This provides an evidence-based reason to preserve a long input history: a model trained only on recent observations could miss persistent and seasonal hydrological behavior. The finding therefore informs two concrete modeling decisions—the use of a recurrent sequence model and a 365-day encoder window—so the EDA directly connects observed river dynamics to the forecasting design.

<p align="center">
  <img src="assets/report-figures/hydrological-memory-acf.png" alt="Autocorrelation of global mean discharge over a 400-day lag" width="920">
</p>

### 3. Rainfall–discharge timing

The dual-axis time series below shows that discharge changes follow rainfall with a visible delay. Lag-correlation analysis found that Pearson correlation peaks at a 2-day lag, while Spearman correlation peaks at a 3-day lag and remains consistently higher. Together, these results support nonlinear temporal sequence modeling.

<p align="center">
  <img src="assets/report-figures/precipitation-discharge-lag.png" alt="Dual-axis time series comparing rainfall and discharge during 2022" width="960">
</p>

### 4. ERA5–TIGGE input compatibility analysis

The forecasting workflow combines two meteorological regimes: ERA5 reanalysis describes the historical context supplied to the encoder, while TIGGE provides the forecast-day inputs used by the decoder. Before using them in the same model, their seasonal patterns, magnitudes, and variability were compared for temperature, pressure, radiation, and precipitation. This analysis checks for distribution shift that could make the model respond to a change in data source rather than to a real change in weather.

Temperature, pressure, and radiation show broadly compatible seasonal behavior, supporting their use across the historical and forecast parts of the sequence after normalization. Total precipitation is the main exception: its scale and variability differ noticeably between ERA5 and TIGGE. Identifying this mismatch is valuable because it exposes a potential source of forecast error before training, motivates source-aware normalization or bias correction, and helps explain why removing ERA5 precipitation slightly improves the ablation results. The comparison therefore serves as an input-quality and modeling-risk assessment, not only as a descriptive visualization.

<p align="center">
  <img src="assets/report-figures/era5-tigge-comparison.png" alt="Five-panel seasonal comparison of ERA5 hindcast and TIGGE forecast variables" width="960">
</p>

### 5. Feature normalization

The displayed comparison shows how Z-score normalization brings ERA5 and TIGGE variables with very different physical scales into a comparable modeling space. Catchment area additionally benefits from a `log1p` transformation because its raw distribution is strongly right-skewed.

<p align="center">
  <img src="assets/report-figures/forcing-normalization.png" alt="Four-panel comparison of ERA5 and TIGGE feature distributions before and after Z-score normalization" width="960">
</p>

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
- The study focuses on South America and a one-day lead time; results should not be generalized to other domains without re-evaluation.
- The current repository does not include a deployed inference service, monitoring, uncertainty estimates, or operational warning thresholds.

## Citation

To cite this repository:

```bibtex
@misc{multi_source_hydrology_forecast,
  title  = {Multi-source Hydrology Forecast},
  author = {Ho Bao Thu and Ha Viet Khanh and Tran Kim Cuong and Dang Thinh Tuong Minh and Nguyen Tat Thanh and Le Anh Son and Hoang Nguyen Long and Nguyen Trong Minh Phuong},
  year   = {2026},
  url    = {https://github.com/Th0w0/multi-source-hydrology-forecast}
}
```
