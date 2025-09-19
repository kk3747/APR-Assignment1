# Assignment-1: Principal Component Analysis on Iris dataset

## Contents
- `code/pca_iris.py` - Python script that performs PCA on the Iris dataset and plots results.
- `figures/pca_scatter.png` - 2D scatter of first two principal components.
- `figures/explained_variance.png` - Explained variance (percentage) of the first 2 components.
- `pca_results.csv` - PCA transformed data with species labels.
- `report.pdf` - Short report with code, explanations and screenshots.

## How to run
```bash
pip install -r requirements.txt
python code/pca_iris.py
```

## Notes
Dataset used: Iris dataset (built-in scikit-learn). PCA performed after standardizing features (zero mean, unit variance).

