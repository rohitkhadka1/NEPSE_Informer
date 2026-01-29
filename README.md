# NEPSE Informer: Stock Price Forecasting

This repository is a specialized implementation of the [Informer](https://arxiv.org/abs/2012.07436) model, tailored specifically for forecasting stock prices on the Nepal Stock Exchange (NEPSE). It leverages the Informer's efficient attention mechanisms to capture long-term dependencies in financial time series data.

## Overview

The original Informer model was designed for long-sequence time-series forecasting (LSTF). We have adapted "financialized" this architecture to predict stock market trends, focusing on the NEPSE index and individual stock prices.

### Key Features
- **NEPSE-Centric**: All data loaders and default configurations are set up for NEPSE data (`nepse_processed.csv`).
- **ProbSparse Attention**: Utilizes the Informer's signature ProbSparse attention mechanism to efficiently handle long sequences, reducing time complexity from $O(L^2)$ to $O(L \log L)$.
- **Directional Loss (Optional)**: Can optionally use a custom loss function that penalizes directional errors, which is crucial for trading strategies.

## Architecture

The model follows an Encoder-Decoder architecture:

1.  **Encoder**: Receives massive long, historical time-series data. It uses ProbSparse self-attention to extract long-term dependencies.
    -   *Distilling Operation*: Halves the input size between layers to highlight dominating attention and reduce memory usage.
2.  **Decoder**: Receives a concatenation of a "start token" (recent history) and a placeholder for the future predictions. It uses masked attention to generate long-term predictions in a generative style.

### Financialization Changes
To adapt Informer for financial data:
-   **Data Loading**: The `Dataset_Custom` class in `data/data_loader.py` has been streamlined to load `nepse_processed.csv`, defaulting to daily (`freq='d'`) resolution.
-   **Features**: The model is configured to handle 'Open', 'High', 'Low', 'Close', and 'Volume' data, with 'Close' price typically being the target (`OT`).
-   **Defaults**: Default hyperparameters (sequence length, prediction length) are tuned for daily stock data patterns.

### Technical Indicators
To enhance the model's predictive power, we pre-calculate several technical indicators that serve as additional input features. These help the model understand market trends, momentum, and volatility.

| Indicator | Full Name | Description | Formula / Logic |
| :--- | :--- | :--- | :--- |
| **SMA** | Simple Moving Average | The average price over a specific period. Smooths out price noise to identify trends. | $SMA_n = \frac{P_1 + P_2 + ... + P_n}{n}$ (where $P$ is Price) |
| **EMA** | Exponential Moving Average | Similar to SMA but gives more weight to recent prices, making it more responsive to new information. | $EMA_t = (V_t \times \frac{s}{1+d}) + EMA_{t-1} \times (1 - \frac{s}{1+d})$ |
| **RSI** | Relative Strength Index | A momentum oscillator measuring the speed and change of price movements. Values > 70 suggest overbought, < 30 suggest oversold. | $RSI = 100 - \frac{100}{1 + RS}$, where $RS = \frac{\text{Avg Gain}}{\text{Avg Loss}}$ |
| **MACD** | Moving Avg Conv Div | A trend-following momentum indicator that shows the relationship between two moving averages of a price. | $MACD = EMA_{12}(Close) - EMA_{26}(Close)$ |
| **Bollinger Bands** | Bollinger Bands (High/Low) | A set of trendlines plotted two standard deviations ($ \sigma $) away from a simple moving average. Measures volatility. | $ Upper = SMA_{20} + (2 \times \sigma) $, $ Lower = SMA_{20} - (2 \times \sigma) $ |
| **ATR** | Average True Range | A measure of market volatility. It decomposes the entire range of an asset price for that period. | $TR = \max[(H-L), |H-C_{prev}|, |L-C_{prev}|]$; $ATR = \text{Mean}(TR)$ |
| **OBV** | On-Balance Volume | Uses volume flow to predict changes in stock price. Adds volume on up days and subtracts on down days. | $OBV_{curr} = OBV_{prev} \pm Volume$ (depending on price move) |

*Note: These are calculated automatically in `scripts/prepare_nepse_data.py`.*

## Usage

### Prerequisites
- Python 3.6+
- PyTorch 1.10+
- Pandas, Numpy, Matplotlib, Scikit-learn

Install dependencies:
```bash
pip install -r requirements.txt
```

### Data Preparation
Ensure your NEPSE data is in `data/nepse_processed.csv`. The expected format includes a `date` column and feature columns (e.g., `close`, `high`, `low`, etc.).

### Training
To train the model on NEPSE data:

```bash
python main_informer.py --model informer --data NEPSE --attn prob --freq d
```

Key Arguments:
-   `--data NEPSE`: Uses the NEPSE data loader.
-   `--target close`: Sets the target column to 'close' (default).
-   `--freq d`: Sets the time frequency to daily.
-   `--pred_len 24`: Length of the prediction sequence.

### Prediction
To make future predictions using a trained model, use the `predict_nepse.py` script. This script automatically loads the latest checkpoint and generates a forecast.

**Basic Usage:**
```bash
python predict_nepse.py --pred_len 7
```

**Arguments:**
-   `--model_path`: (Optional) Specific path to a `.pth` checkpoint. If not provided, it auto-selects the latest one in `./checkpoints/`.
-   `--pred_len`: Number of days to forecast (default: 7).
-   `--no_plot`: Use this flag to suppress the matplotlib visualization (useful for headless servers).

**Output:**
-   Prints the forecasted prices for the next `N` days to the console.
-   Saves a plot image to the results directory.
-   Returns the raw prediction array if imported as a module.



## Acknowledgements
This repo is based on the original [Informer2020](https://github.com/zhouhaoyi/Informer2020) implementation.

## Ask for Suggestions 
The NEPSE_Informer model is currently in pilot phase. We are looking for suggestions to improve the model. Please feel free to provide your suggestions in the issues section or you can email me at rohitkhadka153@gmail.com