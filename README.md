# EDS_TUPM-25-0841_OLARTE
## Air Quality Index (AQI) Analysis Pipeline

**Student:** OLARTE, DENIEL A.  
**Student Number:** TUPM-25-0841  
**Course/Section:** BSECE 1B

---

## Project Description

This project implements a production-level Python data engineering pipeline for analyzing Air Quality Index (AQI) data across India. It applies OOP design, NumPy-based statistical analysis, automated data cleaning, static visualizations, and animated charts.

---

## Repository Structure

```
EDS_TUPM-25-0841_OLARTE/
│
├── main.py                   # Main Python pipeline (OOP, 5 modules)
├── requirements.txt          # Required Python libraries
├── README.md                 # This file
│
├── data/
│   ├── dataset_original.csv  # Original dataset (station_day.csv)
│   └── dataset_cleaned.csv   # Auto-generated cleaned dataset
│
└── outputs/
    ├── static_histogram.png
    ├── static_boxplot.png
    ├── static_scatter.png
    ├── static_heatmap.png
    ├── static_bar_bucket.png
    ├── animation_aqi_trend.gif
    └── animation_pm25_race.gif
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up data folder
Create a `data/` folder and place these CSV files inside it:
- `station_day.csv`
- `stations.csv`
- `city_day.csv`
- `city_hour.csv`

Rename `station_day.csv` to `dataset_original.csv` as well (or keep both).

### 3. Run the pipeline
```bash
python main.py
```

---

## Modules Overview

| Module | Class | Responsibility |
|--------|-------|----------------|
| 1 | `DataIngestion` | Load CSVs with error handling |
| 2 | `DataCleaning` | Handle nulls, duplicates, type errors |
| 3 | `Analysis` | NumPy descriptive, distribution, correlation, comparative stats |
| 4 | `Visualization` | Histogram, Boxplot, Scatter, Heatmap, Bar chart |
| 5 | `AnimationModule` | Animated AQI trend line + PM2.5 bar race |

---

## Dataset Source
Air Quality Data in India — Available on Kaggle:  
https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
