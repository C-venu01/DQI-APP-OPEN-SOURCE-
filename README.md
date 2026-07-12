# Data Quality Intelligence — Phase 1

Multi-Dimensional Data Quality Evaluation dashboard (Streamlit).

## Project structure
```
DQI_APP/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Dependencies
├── README.md
├── .streamlit/
│   └── config.toml         # Streamlit theme config
├── modules/
│   ├── __init__.py
│   ├── analysis.py         # 6 quality dimensions + health score
│   ├── visualization.py    # Plotly chart styling
│   └── export.py           # PDF + CSV report generation
└── docs/                   # Design system documentation
```

## Setup & run
```bash
cd DQI_APP
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501

## Features
- CSV upload (or built-in sample dataset)
- Dataset overview: rows, columns, data types, preview
- Six quality dimensions: Completeness, Accuracy (Z-Score + IQR),
  Consistency, Uniqueness, Class Balance, Label Quality
- Overall weighted Health Score (Excellent / Good / Poor)
- Visualizations: radar chart, missing-value heatmap,
  class distribution, outlier box plots, gauge, dimension bars
- Detailed metrics panel
- PDF and CSV report export
