# --------------------------------------------------------------------------------------
# Simple One-Day Stock Analysis Agent using Random Forest (Classification)
#
# This script uses historical stock data (OHLCV) to predict whether the
# next day's closing price will be higher or lower than the current day's close.
# It uses common technical indicators (MA and RSI) as input features.
#
# Libraries needed: yfinance, pandas, scikit-learn
# Install them using: pip install yfinance pandas scikit-learn numpy
# --------------------------------------------------------------------------------------

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings

# Suppress SettingWithCopyWarning from pandas, which can occur during feature engineering
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
TICKER = 'MSFT'  # Change this to the stock you want to analyze (e.g., 'GOOGL', 'TSLA')
START_DATE = '2020-01-01'
END_DATE = '2024-01-01'
MA_SHORT_WINDOW = 5
MA_LONG_WINDOW = 20
RSI_WINDOW = 14
TEST_SIZE_RATIO = 0.2  # 20% of data used for testing

def calculate_rsi(df, window):
    """Calculates the Relative Strength Index (RSI)."""
    delta = df['Close'].diff(1)
    # Get gains (positive changes) and losses (negative changes)
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    # Calculate Exponential Moving Average (EMA) for gains and losses
    avg_gain = gain.ewm(com=window - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=window - 1, adjust=False).mean()

    # Calculate Relative Strength (RS) and RSI
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def prepare_data(ticker, start_date, end_date):
    """Downloads data, engineers features, and defines the target variable."""
    print(f"1. Downloading data for {ticker} from {start_date} to {end_date}...")
    try:
        df = yf.download(ticker, start=start_date, end=end_date)
        if df.empty:
            raise ValueError(f"No data downloaded for ticker: {ticker}")
    except Exception as e:
        print(f"Error downloading data: {e}")
        return None, None

    # --- Feature Engineering ---
    print("2. Engineering features (MAs and RSI)...")

    # Simple Moving Averages
    df[f'MA_{MA_SHORT_WINDOW}'] = df['Close'].rolling(window=MA_SHORT_WINDOW).mean()
    df[f'MA_{MA_LONG_WINDOW}'] = df['Close'].rolling(window=MA_LONG_WINDOW).mean()

    # Relative Strength Index (RSI)
    df[f'RSI_{RSI_WINDOW}'] = calculate_rsi(df, RSI_WINDOW)

    # Volume (normalized by past 20 days' average volume)
    df['Volume_Ratio'] = df['Volume'] / df['Volume'].rolling(window=20).mean()

    # --- Define the Target Variable (Y) ---

    # We are predicting if the CLOSING PRICE of the NEXT day will be higher (1) or lower/same (0)
    print("3. Defining the target variable (Next Day Movement)...")
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

    # Drop any initial rows that contain NaN values due to the rolling window calculations
    df = df.dropna()

    # Define the final features list
    features = [
        f'MA_{MA_SHORT_WINDOW}',
        f'MA_{MA_LONG_WINDOW}',
        f'RSI_{RSI_WINDOW}',
        'Volume_Ratio',
        'Open', 'High', 'Low' # Also use today's OHLC data
    ]

    # Check if we have enough features after dropping NaNs
    if len(df) < 50:
        print("Warning: Insufficient data remaining after cleaning. Please use a wider date range.")
        return None, None

    X = df[features]
    Y = df['Target']

    return X, Y

def train_and_predict(X, Y):
    """Trains the model, evaluates it, and generates the final prediction."""

    # 4. Split data into training and testing sets
    # We use shuffle=False to maintain the time series order
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=TEST_SIZE_RATIO, shuffle=False)
    print(f"4. Splitting data: {len(X_train)} samples for training, {len(X_test)} for testing.")

    # 5. Initialize and Train the Random Forest Classifier
    print("5. Training Random Forest model...")
    # Random Forest is an ensemble model that works well for classification tasks
    model = RandomForestClassifier(
        n_estimators=100,  # Number of trees in the forest
        max_depth=10,      # Max depth of the tree
        random_state=42    # Ensures reproducibility
    )
    model.fit(X_train, Y_train)

    # 6. Evaluate the model on the test data (Backtesting)
    Y_pred = model.predict(X_test)
    accuracy = accuracy_score(Y_test, Y_pred)
    print(f"\n6. Model Evaluation (Test Accuracy): {accuracy * 100:.2f}%")

    # 7. Generate the FINAL One-Day Prediction
    # We take the features from the very last row of the original X data
    last_data_point = X.tail(1)

    # Check if the last data point is available
    if last_data_point.empty:
        print("\nError: Could not retrieve the last data point for prediction.")
        return

    # Predict the next market day's movement
    next_day_prediction = model.predict(last_data_point)
    prediction_confidence = model.predict_proba(last_data_point)[0]

    # --- Output Result ---
    print("\n==============================================")
    print(f"🎯 AI AGENT'S ONE-DAY ANALYSIS FOR {TICKER}:")
    print("==============================================")

    if next_day_prediction[0] == 1:
        print(f"📈 PREDICTED MOVEMENT: UP (Higher Close)")
        print(f"   Confidence Score: {prediction_confidence[1] * 100:.2f}%")
        print("\nACTION: Consider a BUY or HOLD position.")
    else:
        print(f"📉 PREDICTED MOVEMENT: DOWN or FLAT (Lower/Same Close)")
        print(f"   Confidence Score: {prediction_confidence[0] * 100:.2f}%")
        print("\nACTION: Consider a SELL or AVOID position.")

    print("\nIMPORTANT: This is a simplified educational model. Do not use this for real financial decisions.")

if __name__ == "__main__":
    X_data, Y_data = prepare_data(TICKER, START_DATE, END_DATE)

    if X_data is not None:
        train_and_predict(X_data, Y_data)
