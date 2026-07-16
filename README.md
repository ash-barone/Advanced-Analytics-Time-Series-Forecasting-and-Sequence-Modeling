# Advanced-Analytics-Time-Series-Forecasting-and-Sequence-Modeling
Two approaches to sequential data: One forecasts a value ordered over time. The other classifies text, where the sequence of words informs the meaning.

## The Two Projects

**1. Revenue Forecasting (ARIMA)**
A classical time series model forecasting daily revenue from its own history.
Tests for stationarity, differences the series, selects model order from ACF and
PACF plots, and validates on a held-out period (RMSE about 17% of mean revenue).
A seasonal-strength check confirmed a non-seasonal model was the right call.

**2. Sentiment Analysis (LSTM Neural Network)**
A recurrent neural network classifying review sentiment as positive or negative,
built in TensorFlow/Keras. Reaches 79% test accuracy on 2,700+ reviews, with
early stopping and an honest read on the overfitting the training curves reveal.

## Why These Are Grouped

Both handle sequences where order matters, and they show two toolkits for it:
ARIMA, a statistical model built on autocorrelation, and an LSTM, a neural network
that learns dependencies across a sequence. Seeing them side by side highlights
when a classical approach suffices and when a learned model is worth the added
complexity.

## Tech Stack

Python, statsmodels, TensorFlow/Keras, pandas, NumPy, scikit-learn, NLTK

## Repository Structure

Each project is a self-contained notebook with its own README section below. Data
files are not included; place the referenced files in the project folder before
running. The sentiment notebook runs on Linux or WSL2, since TensorFlow no longer
supports native Windows.

## Note

These projects originated as graduate coursework and have been maintained and
extended since (modernized for current library versions, with added analysis).
See each project's Updates section for details.

---

*Full write-ups for each project follow below.*

# Revenue Forecasting with ARIMA

Time series forecasting of daily telecom revenue using an ARIMA model, with
stationarity testing, order selection, and forecast evaluation.

## Research Question

Can daily revenue be forecast from its own history accurately enough to support
short-term financial planning?

## Dataset

`teleco_time_series.csv`: 731 days of daily revenue (in millions), indexed as a
continuous daily series.

## Approach

- **Stationarity:** Augmented Dickey-Fuller test on the raw series (non-stationary),
  then on the first difference (stationary), giving d = 1.
- **Order selection:** ACF and PACF on the differenced series guided the AR and MA
  terms; settled on ARIMA(1, 1, 0) with a trend term after the MA term proved
  insignificant.
- **Seasonality:** decomposition showed only weak seasonality (strength 0.11), so a
  non-seasonal ARIMA was chosen over SARIMA.
- **Validation:** 80/20 chronological train/test split (no shuffling), forecasting
  the held-out period and comparing to actuals.

## Results

- **RMSE 2.30, MAE 1.82**, with RMSE about 17% of mean revenue: a usable
  short-horizon forecast, not a precise one.
- The series shows a clear upward trend; forecast confidence intervals widen with
  horizon, as expected for ARIMA.

## Key Takeaway

Revenue is forecastable in the short term from its own history, driven mostly by
trend rather than seasonality. The widening intervals argue for treating longer
forecasts as directional rather than exact.

## Tech Stack

Python, pandas, statsmodels, scikit-learn, matplotlib

## Running It

1. Place `teleco_time_series.csv` in the project root.
2. Install dependencies: `pip install pandas statsmodels scikit-learn matplotlib`
3. Open the notebook and run all cells.

## Updates

- **2026-07:** Added a quantitative seasonal-strength check to justify the
  non-seasonal model, and cleaned up legacy prediction arguments.

---

# Sentiment Analysis with an LSTM Neural Network

Classifying the sentiment of product and restaurant reviews as positive or
negative using a recurrent neural network (LSTM) built in TensorFlow/Keras.

## Research Question

Can the sentiment of a short review be predicted from its text using a recurrent
neural network?

## Dataset

2,748 labeled reviews combined from three sources (Amazon, IMDB, Yelp), roughly
balanced between positive and negative. Source files are not included; place the
three `*_labelled.txt` files in the project root before running.

## Approach

- **Text preparation:** normalized unusual characters, stripped punctuation and
  numbers, removed stopwords, and lowercased.
- **Sequence handling:** tokenized to a 4,949-word vocabulary; set maximum sequence
  length to 13 (the 95th percentile of review lengths, since the longest review at
  677 words was a clear outlier); pre-padded and pre-truncated.
- **Model:** embedding layer, spatial dropout, a 50-unit LSTM with dropout, and a
  sigmoid output for binary classification.
- **Training:** Adam optimizer, binary cross-entropy, with early stopping
  (patience 2) to guard against overfitting.

## Results

- **79.1% test accuracy** on a balanced dataset (50% baseline).
- Early stopping halted training at epoch 8. The learning curves show the model
  beginning to overfit: training accuracy kept climbing while validation accuracy
  plateaued near 79%. Dropout reduced but did not eliminate this gap.

## Honest Assessment

79% is a usable but not strong result, and the overfitting is real. Clear next
steps would be pretrained word embeddings, stronger regularization, or more
training data. The value here is a complete, honestly evaluated deep-learning
pipeline rather than a chase for peak accuracy.

## Tech Stack

Python, TensorFlow/Keras, pandas, NumPy, NLTK, scikit-learn

## Running It

1. Place the three `*_labelled.txt` files in the project root.
2. Install dependencies: `pip install tensorflow pandas numpy nltk scikit-learn`
3. Run on Linux or WSL2 (TensorFlow no longer supports native Windows).
4. Open the notebook and run all cells.
