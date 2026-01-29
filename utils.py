# =============================================================================
# GGP-ML utils.py
# Utility functions for Global Geoscience Prediction based on Machine Learning GGP-ML.v1.0.0
#
# Authors: Naeim Mousavi, Javier Fullea, S. Mostafa Mousavi
# Affiliation: Complutense University Madrid (Spain), Harvard University (USA)
#
# Description:
#   This module provides helper functions for:
#     - Loading global volcanic data
#     - Training the Gradient Boosting Regressor (GBRT)
#     - Saving figures
#     - Handling error metrics
#
# License:
# This project is licensed under the MIT License - see the LICENSE file for details.
#
# Copyright (c) 2026 Naeim Mousavi, Javier Fullea, S. Mostafa Mousavi.
# All rights reserved. Unauthorized use or duplication of this code, without the express
# permission of the authors, is prohibited.
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from mpl_toolkits.basemap import Basemap

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, median_absolute_error, r2_score
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

# ---------------------- Constants ----------------------
VMIN, VMAX = 0, 200
MAX_target = 200

OUT_PLOT_DIR = os.getenv("OUT_PLOT_DIR", "plots/")
OUT_PRED_DIR = os.getenv("OUT_PRED_DIR", "predictions/")

os.makedirs(OUT_PLOT_DIR, exist_ok=True)
os.makedirs(OUT_PRED_DIR, exist_ok=True)

GLOBAL_CSV = "global.csv"
GRIS_CSV = "features.csv"

# ---------------------- GBRT PARAMETERS ----------------------
GBRT_PARAMS = dict(
    loss="squared_error",
    learning_rate=0.1,
    n_estimators=1000,
    max_depth=8,
    max_features=0.1,
    subsample=1.0,
#    random_state=42,
    verbose=0,
)

# ---------------------- DATA LOADING ----------------------
def load_data(file=GLOBAL_CSV, test_file=GRIS_CSV, scale_features=True):
    """
    Returns:
        X_train: training features without lon/lat
        y_train: training target
        train_coords: training coordinates (lon/lat)
        X_test: test features
        test_coords: test coordinates (lon/lat)
    """
    train = pd.read_csv(file, index_col=0)
    test = pd.read_csv(test_file, index_col=0)

    # Feature columns (excluding lat, lon, and target)
    feature_cols = train.columns.drop(["target", "lon", "lat"])

    # Split into X (features) and y (target)
    X_train = train[feature_cols]
    y_train = train["target"]
    train_coords = train[["lon", "lat"]]

    X_test = test[feature_cols]
    test_coords = test[["lon", "lat"]]

    # Apply scaling if required
    if scale_features:
        scaler = StandardScaler()
        X_train[feature_cols] = scaler.fit_transform(X_train[feature_cols])  # Scale training features
        X_test[feature_cols] = scaler.transform(X_test[feature_cols])  # Scale test features

    return X_train, y_train, train_coords, X_test, test_coords


# ======================
# MODEL TRAINING
# ======================
def train_gbrt(X_train, y_train, **gbrt_params):
    model = GradientBoostingRegressor(**gbrt_params)
    model.fit(X_train, y_train)
    return model

# ======================
# ERROR SUMMARY
# ======================
def error_summary(y_true, y_pred):
    """
    Returns:
        R2, normalized RMSE, normalized MAE, normalized MedAE
    """
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    med = median_absolute_error(y_true, y_pred)

    y_mean = np.mean(y_true)
    if y_mean == 0:
        y_mean = 1.0  # avoid division by zero

    return r2, rmse / y_mean, mae / y_mean, med / y_mean

# ======================
# 80/20 CROSS-VALIDATION
# ======================
def train_test_split_cv(model, X, y, test_size=0.2, random_state=42):
    """
    Performs 80/20 train/test split CV.
    Returns metrics, split indices, and predictions.
    """
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )

    model_fit = clone(model)
    model_fit.fit(X_tr, y_tr)
    y_pred = model_fit.predict(X_val)

    r2, norm_rmse, norm_mae, norm_medae = error_summary(y_val, y_pred)

    return {
        "R2": r2,
        "NormRMSE": norm_rmse,
        "NormMAE": norm_mae,
        "NormMedAE": norm_medae,
        "X_train": X_tr,
        "y_train": y_tr,
        "X_val": X_val,
        "y_val": y_val,
        "y_pred": y_pred
    }

# ======================
# PLOTTING
# ======================
def save_cur_fig(filename, title=None):
    if title:
        plt.gca().set_title(title)
    plt.savefig(os.path.join(OUT_PLOT_DIR, filename), dpi=400)
    plt.clf()

def plot_prediction_points(lons, lats, target, vmin=VMIN, vmax=VMAX, cmap="magma", filename="predicted_map.png"):
    fig, ax = plt.subplots(figsize=(12, 8))
    m = Basemap(projection="robin", lon_0=0, resolution="c", ax=ax)
    m.drawcoastlines(color="gray", linewidth=0.5)
    m.drawmapboundary()
    m.drawlsmask(land_color="white", ocean_color="#e8f4f8")

    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    sc = m.scatter(lons, lats, c=target, s=40, cmap=cmap, latlon=True, norm=norm)
    cbar = m.colorbar(sc, location="bottom", pad="10%")
    cbar.set_label("target (unit)")

    plt.savefig(os.path.join(OUT_PLOT_DIR, filename), dpi=400)
    plt.clf()

def plot_values_histogram(targetvalues, max_target=MAX_target, title="Histogram", filename="histogram.png"):
    plt.figure(figsize=(6, 4))
    plt.hist(targetvalues, bins=np.linspace(0, max_target, 61), color="k", edgecolor="k", alpha=0.7)
    plt.xlabel("target (unit)")
    plt.ylabel("Frequency")
    plt.grid(linestyle="dotted", alpha=0.6)
    plt.title(title)

    mean_val = np.mean(targetvalues)
    std_val = np.std(targetvalues)
    plt.text(
        0.98, 0.95, f"Mean: {mean_val:.2f}\nStd: {std_val:.2f}",
        transform=plt.gca().transAxes,
        fontsize=10,
        va="top", ha="right",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="black")
    )

    plt.savefig(os.path.join(OUT_PLOT_DIR, filename), dpi=400)
    plt.clf()

# ======================
# PLOT TRAIN/VAL SPLIT MAP
# ======================
def plot_train_val_split_map(train_coords, val_coords, filename="train_val_split.png"):
    """
    Plot training (blue) and validation (red) points at their actual coordinates.
    Empty red circles show validation points; blue shows training points.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    m = Basemap(projection="robin", lon_0=0, resolution="c", ax=ax)
    m.drawcoastlines(color="gray", linewidth=0.5)
    m.drawmapboundary()
    m.drawlsmask(land_color="white", ocean_color="#e8f4f8")

    # Plot training points (blue, semi-transparent)
    m.scatter(train_coords['lon'], train_coords['lat'], s=50, c='blue', alpha=0.5, label='Train', edgecolors='k', linewidths=0.2, latlon=True)

    # Plot validation points (red, empty circles)
    m.scatter(val_coords['lon'], val_coords['lat'], s=50, facecolors='none', edgecolors='red', linewidths=1.0, label='Validation', latlon=True)

    plt.legend()
    plt.savefig(os.path.join(OUT_PLOT_DIR, filename), dpi=400)
    plt.clf()

# ======================
# SAVE PREDICTIONS
# ======================
def save_predictions(lons, lats, predictions, filename="predictions.csv"):
    df = pd.DataFrame({
        "lon": lons,
        "lat": lats,
        "predicted_target": predictions
    })
    df.to_csv(os.path.join(OUT_PRED_DIR, filename), index=False)
