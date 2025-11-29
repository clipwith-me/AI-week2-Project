# Setup Guide

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/clipwith-me/AI-week2-Project.git
cd AI-week2-Project
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Complete Pipeline
```bash
python src/main.py
```

This will:
- Generate synthetic air quality data for 20 cities
- Train a Random Forest model for AQI prediction
- Perform K-Means clustering to group cities by pollution patterns
- Generate visualizations in the `results/` folder
- Save trained models in the `models/` folder

### 4. Run Individual Components

**Data Generation Only:**
```bash
python src/data_preprocessing.py
```

**Supervised Learning (AQI Prediction):**
```bash
python src/supervised_model.py
```

**Unsupervised Learning (City Clustering):**
```bash
python src/unsupervised_model.py
```

## Output Files

After running the pipeline, you'll find:

### Visualizations (`results/` folder)
- `feature_importance.png` - Which factors most affect air quality
- `prediction_results.png` - Actual vs predicted AQI values
- `performance_metrics.png` - Model accuracy metrics
- `city_clusters.png` - Cities grouped by pollution patterns
- `cluster_comparison.png` - Comparison of cluster characteristics
- `elbow_analysis.png` - Optimal cluster selection analysis

### Trained Models (`models/` folder)
- `aqi_prediction_model.pkl` - Random Forest regressor (2.5 MB)
- `pollution_clustering_model.pkl` - K-Means clustering model (2.7 KB)

## System Requirements

- Python 3.8 or higher
- 1 GB free disk space
- 4 GB RAM recommended
- Internet connection for initial package installation

## Troubleshooting

**Issue:** `ModuleNotFoundError: No module named 'numpy'`
**Solution:** Run `pip install -r requirements.txt`

**Issue:** Plots not displaying
**Solution:** Plots are automatically saved to `results/` folder. Check there.

**Issue:** Permission errors
**Solution:** Use `python -m pip install --user -r requirements.txt`

## Next Steps

1. Review the visualizations in `results/`
2. Read the comprehensive report in `REPORT.md`
3. Explore modifying parameters in the code
4. Try integrating real air quality data from APIs

## Support

For questions or issues, please create an issue on GitHub or contact through PLP Academy forums.
