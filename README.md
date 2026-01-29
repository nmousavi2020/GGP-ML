
# Global Geoscience Prediction based on Machine Learning (GGP-ML)

## License

This project is licensed under the MIT License - see the LICENSE file for details.

Copyright (c) 2026 Naeim Mousavi, Javier Fullea, S. Mostafa Mousavi.
All rights reserved. Unauthorized use or duplication of this code, without the express permission of the authors, is prohibited.

---

## Citation

This repository contains the data and code used to reproduce the results published in:

Mousavi, N., Fullea, J., and Mousavi, S.M. (2026). Geophysical Property Prediction: A Machine Learning Approach, EGU General Assembly 2026, Vienna, Austria, 3–8 May 2026, EGU26-4281.

Mousavi, N., Fullea, J., and Mousavi, S. M.(2026), A Machine Learning Approach for Volcanic Eruption Mass Estimation, Journal of Geophysical Research - Machine Learning and Computation (submitted).

---

## Description

This project provides a **machine learning framework** for predicting **geophysical properties** based on a dataset of relevant features. 
The framework uses **Gradient Boosting Regression Trees (GBRT)** for regression tasks, and the methodology is designed to generalize to various geophysical targets, 
including but not limited to volcanic activity, geological phenomena, and other environmental predictions.

### Workflow:

1. **Data Loading & Preprocessing** – Load and preprocess data for model training.
2. **Train/Test Split with Cross-Validation** – Split the dataset into training and test sets, and apply cross-validation.
3. **Model Training & Evaluation** – Train the GBRT model on the dataset and evaluate its performance.
4. **Feature Importance Analysis** – Evaluate the importance of each feature in the model using techniques like **Feature Importance** and **Permutation Importance**.
5. **Prediction** – Make predictions on new data based on trained models.
6. **Visualization** – Visualize prediction results, feature importance, and errors.
7. **Saving Predictions** – Save model predictions for further analysis or reporting.

---

### Files:

* **[global.csv](global.csv)**: Contains features and the **target** values for training the model.
* **[features.csv](features.csv)**: Contains feature data for making predictions (without **target** values).

For citation, please refer to the references provided above.

---

### System Requirements:

* Python 3.8 or newer.
* Anaconda or Miniconda distribution (recommended for managing Python environments).
* Necessary development tools and build toolchain.

### For Anaconda Users:

1. Install **Anaconda** (if not installed already) from [here](https://www.anaconda.com/products/individual).

2. Create a new Conda environment and install the required dependencies:

```bash
$ conda create -n ggp-ml python=3.8
$ conda activate ggp-ml
$ conda install --file requirements.txt
```

### Usage

After setting up the Conda environment, you can run the Jupyter notebooks to reproduce the results.

1. Launch Jupyter Notebook:

```bash
$ jupyter notebook
```

2. Open the following notebooks to reproduce the analysis:

* **Model Training & Predictions**: Open and run `Globe_predictor.ipynb` for model training and predictions.
* **Feature Importance Analysis**: Open and run `Feature_importance.ipynb` or `Permutation_importance.ipynb` for feature importance analysis.
* **Performance Evaluation**: Open and run `Performance_plots.ipynb` for evaluating prediction errors.

---

This version assumes you are using **Jupyter notebooks** within **Anaconda**, and simplifies the setup for Anaconda users. Let me know if you need further modifications!

```

Make sure to modify the paths to the datasets (`global.csv` and `features.csv`) in the scripts if needed.

---

## Features

The dataset includes the following:

* `feature_1`: First geophysical/geological feature
* `feature_2`: Second geophysical/geological feature
* `feature_3`: Third geophysical/geological feature
* `feature_4`: Fourth geophysical/geological feature
* `feature_5`: Fifth geophysical/geological feature
* `feature_6`: Sixth geophysical/geological feature
* `feature_7`: Seventh geophysical/geological feature
* `feature_8`: eighth geophysical/geological feature

---

## Datasets

### Available Datasets:

* **Global Dataset (`global.csv`)**: Includes both features and **target** values for training the model.
* **Prediction Dataset (`features.csv`)**: Includes feature data for making predictions (no **target** values).

---

### Notes:

* The **`global.csv`** file is used for model training and includes both features and **target** values (the target is the value being predicted).
* The **`features.csv`** file is used for making predictions and contains feature data (without **target** values).

---

This version now clearly indicates that the **target** is the value being predicted, and the dataset is structured accordingly. Let me know if you need any more changes!
