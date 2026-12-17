# Sales Prediction Dashboard

A small machine-learning dashboard that explores a sales dataset, fits a Random Forest regression model, and provides interactive sales predictions from user-entered feature values.

## Features

- Load and preview the included sales CSV dataset.
- Detect numeric columns and use the final numeric column as the prediction target.
- Fit a `RandomForestRegressor` model.
- Inspect a correlation heatmap for numeric variables.
- Explore feature-versus-target relationships.
- Enter feature values and view a model prediction.

## Technology

- Python
- Streamlit
- Pandas
- scikit-learn
- Matplotlib
- Seaborn

## Repository structure

```text
Sales-Prediction/
├── SALES_PREDICTION/
│   ├── app.py
│   ├── sales.csv
│   └── screenshots/
└── README.md
```

## Run locally

Python 3.10+ is recommended.

```bash
git clone https://github.com/biswajitpatgiri41-rgb/Sales-Prediction.git
cd Sales-Prediction
python -m venv .venv
```

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install streamlit pandas scikit-learn matplotlib seaborn
streamlit run SALES_PREDICTION/app.py
```

**macOS / Linux**
```bash
source .venv/bin/activate
python -m pip install streamlit pandas scikit-learn matplotlib seaborn
streamlit run SALES_PREDICTION/app.py
```

## Important modelling notes

This repository is an educational prototype. The current app fits the model on the loaded dataset and does not yet include a train/test split, cross-validation, hyperparameter tuning, or an independent evaluation report. Predictions should therefore be treated as demonstrations, not validated business forecasts.

The app currently infers the target as the last numeric column and uses the other numeric columns as features. Review the dataset schema before using a different CSV.

## Roadmap

- Add an explicit target-column selector.
- Add train/test split and cross-validation.
- Report MAE, RMSE, and R² on held-out data.
- Compare a baseline model with Random Forest.
- Add feature validation and prediction-range checks.
- Document dataset provenance and units.

## Contributing

Bug reports and focused improvements are welcome. Include the dataset schema and reproducible steps when reporting issues.

## License

No license is currently declared. All rights remain with the repository owner unless a license is added.
