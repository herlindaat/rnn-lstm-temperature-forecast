# Temperature Forecasting with SimpleRNN and LSTM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/USERNAME/REPO_NAME/blob/main/notebooks/rnn_lstm_jena_temperature_forecast.ipynb)

A comparison of recurrent neural networks (SimpleRNN and LSTM) against a baseline and a feedforward network for 24-hour-ahead temperature forecasting on the Jena Climate dataset.

**Author:**Herlinda Angelica Tanjaya (2802397754)
**Course:** Deep Learning, BINUS UNIVERSITY

## Table of Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [References](#references)

---

## 1. Introduction

Sequential data is data in which the order of observations carries information, such as text, speech, sensor signals, and time series. Conventional feedforward neural networks treat every input independently, require a fixed input size, and have no memory of earlier inputs. Recurrent Neural Networks (RNNs) address this by reusing the same weights at every time step and passing a hidden state forward, so each output can depend on everything seen so far. The hidden state is computed as `h_t = tanh(W_xh x_t + W_hh h_(t-1) + b)`.

Vanilla RNNs are trained with Backpropagation Through Time, and they suffer from the vanishing gradient problem. Gradients are multiplied by the recurrent matrix and the activation derivative at every step, so they shrink exponentially and the network struggles to learn long-term dependencies. Long Short-Term Memory (LSTM) networks reduce this problem by adding a cell state that is updated additively and by using forget, input, and output gates that decide what to keep, write, and expose.

This project applies both architectures to a real time-series problem and compares them on the same data and training setup.

## 2. Case Description

Accurate short-term temperature forecasting supports energy demand planning, agricultural scheduling, and logistics. Heating and cooling loads, crop protection decisions, and transport conditions all depend on knowing what the weather will be like a day ahead. Temperature is hard to predict because it follows a strong daily cycle and a yearly seasonal cycle, and it is also affected by pressure, humidity, wind, and sudden weather changes.

This project treats the task as a supervised time-series regression problem. The model reads the previous 120 hours (five days) of meteorological measurements and predicts the air temperature 24 hours after the last observation. Four approaches are compared on the same data and training setup:

| Model | Description |
|---|---|
| Baseline | Repeats the last observed temperature (no learning) |
| Dense | Flattens the 120-step window into one vector (no memory, no weight sharing across time) |
| SimpleRNN | 32 recurrent units with dropout 0.2 |
| LSTM | 32 LSTM units with dropout 0.2 |

All networks are trained with mean squared error loss and the RMSprop optimizer, with early stopping on validation loss (patience 3, up to 15 epochs). Performance is judged on a held-out, chronologically later test set using mean absolute error (MAE) in degrees Celsius.

## 3. Data Description

The dataset is the Jena Climate dataset recorded by the Max Planck Institute for Biogeochemistry. It contains measurements from a single weather station in Jena, Germany, recorded every 10 minutes between January 2009 and December 2016. That gives about 420,000 readings over roughly eight years. Each record includes the following 14 variables:

| Variable | Description |
|---|---|
| `p (mbar)` | Air pressure |
| `T (degC)` | Air temperature (prediction target) |
| `Tpot (K)` | Potential temperature |
| `Tdew (degC)` | Dew point temperature |
| `rh (%)` | Relative humidity |
| `VPmax (mbar)` | Saturation vapor pressure |
| `VPact (mbar)` | Vapor pressure |
| `VPdef (mbar)` | Vapor pressure deficit |
| `sh (g/kg)` | Specific humidity |
| `H2OC (mmol/mol)` | Water vapor concentration |
| `rho (g/m**3)` | Air density |
| `wv (m/s)` | Wind speed |
| `max. wv (m/s)` | Maximum wind speed |
| `wd (deg)` | Wind direction |

**Source:** the file is downloaded automatically by the notebook from `https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip`. It is not stored in this repository.

### Preprocessing

- **Resampling.** The 10-minute data is subsampled to one reading per hour, which gives about 70,000 hourly samples.
- **Invalid values.** The wind speed columns contain the invalid value -9999, which is replaced with 0.
- **Wind features.** Wind direction in degrees is a poor model input (359 and 1 are close), so wind speed and direction are converted into x and y wind vectors (`Wx`, `Wy`, `max Wx`, `max Wy`).
- **Time features.** Time of day and time of year are encoded with sine and cosine features so the model can see daily and yearly cycles.
- **Final feature set.** 19 features per time step.
- **Chronological split.** 70% training, 15% validation, 15% test, without shuffling across the split, so the test set is the model's future.
- **Normalization.** All features are standardized using the mean and standard deviation of the training set only, to avoid data leakage.
- **Windowing.** Each sample is a window of 120 consecutive hourly steps with 19 features. The target is the normalized temperature 24 hours after the last step.

## 4. Performance Analysis

### Evaluation setup

- **Metric:** MAE in degrees Celsius on the test set (lower is better).
- **Same data and settings for all models:** window length 120, batch size 256, RMSprop, MSE loss, early stopping on validation loss.
- **Random seed:** 42.

### Results

> Fill in this table with the numbers printed at the end of the notebook.

| Model | Test MAE (°C) |
|---|---|
| Baseline (last value) | TBD |
| Dense | TBD |
| SimpleRNN | TBD |
| LSTM | TBD |

### Training curves

![Training and validation loss](images/loss_curves.png)

### Forecast versus actual

![LSTM forecast versus actual temperature](images/lstm_forecast.png)

### Analysis

> Replace the bracketed parts after you have run the notebook.

- **Against the baseline.** [State whether each network beats the baseline and by how many degrees.] Temperature has a strong daily cycle, so the baseline is already a strong reference, and large improvements are not expected.
- **Dense versus recurrent models.** [Compare the Dense model with SimpleRNN and LSTM.] The Dense model has no memory and learns a separate weight for every position in the window, while recurrent models share weights across time.
- **SimpleRNN versus LSTM.** [Compare the two.] A 120-step window is long enough for the vanishing gradient problem to affect SimpleRNN, while the LSTM cell state gives gradients a path that is not repeatedly squashed.
- **Training behavior.** [Describe the loss curves: where validation loss stopped improving, and whether there is overfitting.]
- **Forecast quality.** [Describe how closely the LSTM forecast follows the actual curve, and where it fails, for example during sudden weather changes.]

### Limitations and future work

- The data comes from a single station, so results may not generalize to other climates.
- Only 32 units, one layer, and one window length were tried, with no hyperparameter search.
- Possible extensions: GRU, stacked or bidirectional LSTM, different window lengths (24, 240), different horizons (6 or 72 hours), and additional metrics such as RMSE and R².

## 5. Coding

### Repository structure

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── rnn_lstm_jena_temperature_forecast.ipynb
└── images/
    ├── loss_curves.png
    └── lstm_forecast.png
```

### How to run

**Option 1: Google Colab (recommended).** Click the "Open In Colab" badge at the top of this page. Choose `Runtime > Change runtime type > T4 GPU`, then run all cells in order. The dataset is downloaded automatically.

**Option 2: locally.**

```bash
git clone https://github.com/USERNAME/REPO_NAME.git
cd REPO_NAME
pip install -r requirements.txt
jupyter notebook notebooks/rnn_lstm_jena_temperature_forecast.ipynb
```

### Requirements

```
tensorflow>=2.16
numpy
pandas
matplotlib
jupyter
```

## References

- Max Planck Institute for Biogeochemistry, Jena Climate dataset: <https://www.bgc-jena.mpg.de/wetter/>
- TensorFlow, Time series forecasting tutorial: <https://www.tensorflow.org/tutorials/structured_data/time_series>
- Hochreiter, S., and Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735-1780.
- Chollet, F. *Deep Learning with Python*, Manning Publications.
