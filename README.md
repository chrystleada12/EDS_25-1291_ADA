# EDS_25-1291_ADA
## ENV-01: Thermal Inversion & CO Trapping — Southeast Asia
**Course:** Computer Programming 1 | Academic Year 2026  
**Topic:** Environmental Engineering — Pillar 1, Topic Concept 01  
**Dataset:** [Global Air Pollution Data](https://www.kaggle.com/datasets/sazidthe1/global-air-pollution-data)  
**Unique Filter:** Southeast Asia (Philippines, Indonesia, Thailand, Malaysia, Myanmar, Cambodia, Singapore)

---

## Project Structure
```
EDS_25-1291_ADA
├── main.py                  ← Full Python pipeline (4 modules)
├── requirements.txt         ← Python dependencies
├── README.md                ← This file
├── data/
│   ├── dataset_original.csv ← Raw Kaggle dataset (place here before running)
│   └── dataset_cleaned.csv  ← Cleaned & filtered (SE Asia only, auto-generated)
└── outputs/
    ├── static_01_histogram_aqi.png
    ├── static_02_boxplot_country.png
    ├── static_03_heatmap_correlation.png
    ├── static_04_scatter_co_pm25.png
    ├── animation_01_country_aqi.gif
    └── animation_02_pollutant_sweep.gif
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place the dataset
Download `dataset_original.csv` from the Kaggle link above and place it in the `data/` folder.

### 3. Run the pipeline
```bash
python main.py
```

All outputs (cleaned CSV + 4 static plots + 2 animations) will be saved to `outputs/`.

---

## Pipeline Architecture (4 Modules)

| Module | Class | Responsibility |
|---|---|---|
| 1 | `DataIngestion` | Load CSV, apply SE Asia unique filter |
| 2 | `DataCleaning` | Null handling, deduplication, type correction, IQR outlier removal |
| 3 | `StatisticalAnalysis` | NumPy descriptive stats, correlation, comparative t-test |
| 4 | `Visualization` | 4 static plots + 2 animated GIFs |

---

## Key Findings
- **Mean AQI (SE Asia): 60.41** — falls in the "Moderate" EPA category
- **PM2.5 dominates** overall AQI with a Pearson r = **0.991**
- **CO-elevated cities** show mean AQI of **66.90 vs 40.24** (p < 0.0001) — statistically significant evidence of CO-driven thermal trapping
- **Indonesia and Singapore** record the highest mean AQI among SE Asian nations

---

## Libraries Used
- `numpy` — mandatory statistical computations
- `pandas` — data ingestion and manipulation
- `matplotlib` — static and animated visualizations
- `scipy.stats` — skewness, kurtosis, t-test, z-score
