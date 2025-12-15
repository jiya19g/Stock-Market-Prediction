# OPTIMISED STOCK MARKET PREDICTION USING STACKED ENSEMBLE MACHINE LEARNING AND BI-DIRECTIONAL RECURRENT NEURAL NETWORK

## Title
OPTIMISED STOCK MARKET PREDICTION USING STACKED ENSEMBLE MACHINE LEARNING AND BI-DIRECTIONAL RECURRENT NEURAL NETWORK

## Description
This repository contains notebooks that train, evaluate, and ensemble multiple tree-based and sequence models on historical Apple Inc. (AAPL) daily price data. The goal is to demonstrate preprocessing, feature engineering, model selection, and stacked-ensemble workflows for time-series forecasting.

## Why this project is useful
- Compares classic and modern forecasting approaches (tree-based and deep learning) on a high-quality financial dataset.  
- Demonstrates a stacked-ensemble framework that combines complementary model classes to improve robustness.  
- Useful as a benchmark for research and applied model development on equity price forecasting tasks.

## Dataset Information
- Base dataset: Oleh Onyshchak. (2020). Stock Market Dataset [Data set]. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/1054465 (see Citations).  
- Source and extension:
  - Original Kaggle dataset was collected via the Yahoo Finance API using the Python `yfinance` package and contained historical daily prices through April 2020.
  - A custom Python script (not included in the repo) was used to extend the dataset through 2024-10-15 to ensure recent market behavior is included.
- Format and structure:
  - CSV format, one file per ticker (this repo includes [AAPL.csv](AAPL.csv)).
  - Consistent columns: `Date`, `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume`.
- Column meanings and relevance:
  - `Date` — trading date (time index for time-series splits).
  - `Open`, `High`, `Low`, `Close`, `Adj Close` — price measures; `Adj Close` corrects for corporate actions and is useful for long-term comparisons. Price features form the primary predictive signals and are subject to skewness and heteroskedasticity.
  - `Volume` — traded volume; provides information about liquidity and volatility clustering.
- Notes: The CSV layout and naming are preserved to ensure straightforward loading with `pandas.read_csv(..., parse_dates=['Date'])`.

## Asset selection justification
Apple Inc. (AAPL) was chosen because:
- High liquidity and global relevance (widely traded, included in S&P 500 and NASDAQ-100).  
- Large historical record (over 11,000 daily observations after extension), enabling robust train/validation/test splits and long-horizon pattern discovery.  
- Captures market cycles, volatility clustering, structural regime shifts, and technology-sector dynamics that make it a representative benchmark for forecasting models.

## Repository contents (files)
- [AAPL.csv](AAPL.csv)  
- [BiGru_individual_model.ipynb](BiGru_individual_model.ipynb)  
- [BiGru_stacked_model.ipynb](BiGru_stacked_model.ipynb)  
- [BiLSTM_+_XGB_stacked_model.ipynb](BiLSTM_+_XGB_stacked_model.ipynb)  
- [BiLSTM_individual_model.ipynb](BiLSTM_individual_model.ipynb)  
- [Catboost_individual_model.ipynb](Catboost_individual_model.ipynb)  
- [LightGBM_individual_model.ipynb](LightGBM_individual_model.ipynb)  
- [RandomForestRegressor_individual_model.ipynb](RandomForestRegressor_individual_model.ipynb)  
- [XGBoost + CatBoost + LightGBM → Random Forest.ipynb](XGBoost + CatBoost + LightGBM → Random Forest.ipynb)  
- [XGBoost_individual_model.ipynb](XGBoost_individual_model.ipynb)  

Open any notebook in Jupyter or VS Code to inspect implementation details and cell outputs.

## Code information
- Notebooks implement: data loading, EDA, feature engineering, model training, hyperparameter tuning, stacking, and evaluation.
- Key notebooks:
  - [`BiLSTM_individual_model.ipynb`](BiLSTM_individual_model.ipynb) — Bi-LSTM experiments and training pipeline.
  - [`BiGru_individual_model.ipynb`](BiGru_individual_model.ipynb) — Bi-GRU experiments.
  - [`XGBoost_individual_model.ipynb`](XGBoost_individual_model.ipynb), [`LightGBM_individual_model.ipynb`](LightGBM_individual_model.ipynb), [`Catboost_individual_model.ipynb`](Catboost_individual_model.ipynb), [`RandomForestRegressor_individual_model.ipynb`](RandomForestRegressor_individual_model.ipynb) — tree-based baselines.
  - [`BiGru_stacked_model.ipynb`](BiGru_stacked_model.ipynb), [`BiLSTM_+_XGB_stacked_model.ipynb`](BiLSTM_+_XGB_stacked_model.ipynb), [`XGBoost + CatBoost + LightGBM → Random Forest.ipynb`](XGBoost + CatBoost + LightGBM → Random Forest.ipynb) — stacking / ensemble pipelines.

## Methodology

### Background & forecasting challenges
- Stock price forecasting is challenged by strong nonlinearity, heteroskedasticity (time-varying volatility), and regime changes.  
- Classical models (ARIMA, GARCH) are interpretable but limited in capturing complex nonlinear interactions and cross-feature effects.  
- Machine learning and deep learning methods (tree ensembles and RNNs) are used to capture nonlinearities, higher-order interactions, and temporal dependencies.

### Model framework
- Base learners:
  - Tree-based: XGBoost, LightGBM, CatBoost, Random Forest — effective for tabular features and engineered statistics.
  - Deep learning: Bidirectional LSTM (Bi-LSTM) and Bidirectional GRU (Bi-GRU) — capture sequential patterns and multi-step temporal dependencies.
- Ensemble: stacked approach where base learners produce out-of-fold predictions that are used to train a meta-learner (commonly Random Forest or another tree model).
- Architectures: multiple hidden-layer configurations were explored for RNNs (varying layer depth and hidden units), documented in respective notebooks.

### Hyperparameter optimization
- Hyperparameter search used modern black-box optimization:
  - Optuna for efficient Bayesian-style search with pruning.
  - Bayesian Optimization with HyperBand (BOHB) for resource-aware tuning across configurations.
- Each notebook documents the objective, search space, and final selected hyperparameters.

## Feature engineering & selection

### Weekend effect (mon_fri)
- A binary feature `mon_fri` created to capture weekday patterns:
  - `1` for Monday or Friday, `0` for other weekdays.
- Created from the `Date` index. Exploratory analysis showed limited statistical significance, but the feature was retained because it can capture weekly rebalancing and end-start week flows that occasionally affect returns.

### Outlier detection and retention
- Multiple statistical methods (IQR, z-score, rolling-statistics) were used to flag outliers.
- Outliers were retained, not removed, to preserve extreme market events (crashes, gaps) that are informative for model generalization and are supported by prior empirical and deep-learning studies.

### Skewness correction
- Right skew was detected in raw price features. Multiple transforms were compared (log, Yeo–Johnson, Box–Cox).
- Selected transform: Box–Cox applied to `Open`, `High`, `Low`, `Close`, `Adj Close` → results denoted as `*_boxcox`.
- Benefits: variance stabilization, reduced skewness, and improved numerical stability for optimization and gradient-based training.

### Feature selection
- Target for selection: `Close_boxcox`.
- Selection method: `SelectKBest` with `f_regression` to maintain transparency and computational efficiency.
- Selected features (example final set): `Open_boxcox`, `High_boxcox`, `Low_boxcox` — chosen for predictive relevance and to reduce overfitting risk while keeping models interpretable.
- Implementation details are in each notebook where `SelectKBest` is run prior to model training.

## Modeling & evaluation
- Time-aware splits are used (no random shuffling) to avoid look-ahead bias: train → validation → test chronological split.
- Standard point-forecast metrics implemented across notebooks (e.g., RMSE).
- Example metric (used across notebooks): $$RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

## Usage instructions
1. Create and activate a Python environment:
```sh
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
.venv\Scripts\activate      # Windows
pip install --upgrade pip
```
2. Install core dependencies (not exhaustive; notebooks show exact imports):
```sh
pip install pandas numpy scikit-learn matplotlib seaborn jupyterlab optuna xgboost lightgbm catboost tensorflow
```
3. Start Jupyter and open a notebook:
```sh
jupyter lab
```
4. Typical workflow:
   - Open [`AAPL.csv`](AAPL.csv) and confirm `Date` parsing.
   - Run EDA cells, then preprocessing cells (Box–Cox transform, `mon_fri`), then model training cells in order.
   - Run hyperparameter tuning cells if reproducible tuning is desired.

## Requirements
- Python 3.8+ recommended.  
- Key libraries: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `tensorflow` (or preferred DL backend), `xgboost`, `lightgbm`, `catboost`, `optuna`.  
- JupyterLab or VS Code with Jupyter extension for interactive execution.

## Where to get help
- Open an issue on this repository for questions or reproducibility requests.  
- Inspect cell outputs and comments in the notebooks listed above for implementation hints.

## Citations
- Dataset (base source):  
  Oleh Onyshchak. (2020). Stock Market Dataset [Data set]. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/1054465

## License & Contribution Guidelines
- See repository-level files: [LICENSE](LICENSE) and [CONTRIBUTING.md](CONTRIBUTING.md) for license terms and contribution instructions (do not include full text here).

## Maintainers and contributors
- Check the repository's GitHub contributors list for maintainers and recent contributors. Contributions are welcome via issues and pull requests.


