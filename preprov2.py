import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler

def preprocess_generation_data(df):
    """
    Preprocesses the generation data DataFrame.
    """
    df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'], format='%d-%m-%Y %H:%M')
    df.set_index('DATE_TIME', inplace=True)
    df.sort_index(inplace=True)
    df.drop(['PLANT_ID', 'SOURCE_KEY'], axis=1, inplace=True)
    df.fillna(0, inplace=True)
    return df

def preprocess_weather_data(df):
    """
    Preprocesses the weather data DataFrame.
    """
    df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'], format='%Y-%m-%d %H:%M:%S')
    df.set_index('DATE_TIME', inplace=True)
    df.sort_index(inplace=True)
    df.drop(['PLANT_ID', 'SOURCE_KEY'], axis=1, inplace=True)
    # Correctly fill missing IRRADIATION values with 0
    df['IRRADIATION'] = df['IRRADIATION'].fillna(0)
    # Fill remaining NaNs using linear interpolation
    df.interpolate(method='linear', inplace=True)
    return df

def create_sequences(data, seq_length):
    """
    Creates sequences for the LSTM model.
    """
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(data[i + seq_length, 0]) # Assuming 'AC_POWER' is the first feature
    return np.array(X), np.array(y)

def merge_and_save_data(gen_df, weather_df, seq_length=24):
    """
    Merges generation and weather data, normalizes it, and saves it.
    """
    # Merge the dataframes on the index
    merged_df = pd.merge(gen_df, weather_df, how='left', left_index=True, right_index=True)

    # Fill NaN values with 0 after the merge to ensure no data is dropped
    merged_df.fillna(0, inplace=True)
    
    # Store the max AC_POWER before normalization for later inverse transformation
    max_power = merged_df['AC_POWER'].max()
    
    # Select the features for the model
    features = ['AC_POWER', 'DC_POWER', 'DAILY_YIELD', 'TOTAL_YIELD', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION']
    data = merged_df[features]
    
    # Add time-based features
    data['hour'] = data.index.hour
    data['dayofweek'] = data.index.dayofweek
    data['month'] = data.index.month
    
    # Normalize the data
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    
    # Create sequences for LSTM
    X, y = create_sequences(scaled_data, seq_length)
    
    # Split data into train and test sets (80/20)
    split_index = int(len(X) * 0.8)
    X_train, y_train = X[:split_index], y[:split_index]
    X_test, y_test = X[split_index:], y[split_index:]
    
    # Get the file path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, 'solar_preprocessed_data_v2.npz')

    # Save the processed data and the max_power value
    np.savez(file_path, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, max_power=max_power)
    print(f"Data preprocessed and saved to {file_path}")

# --- Main execution flow ---
if __name__ == "__main__":
    print("Starting data preprocessing...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    gen_file_path = os.path.join(base_dir, 'Plant_1_Generation_Data.csv')
    weather_file_path = os.path.join(base_dir, 'Plant_1_Weather_Sensor_Data.csv')

    # Load data
    gen_df = pd.read_csv(gen_file_path)
    weather_df = pd.read_csv(weather_file_path)

    print(f"File loaded: {os.path.basename(gen_file_path)}")
    print(f"File loaded: {os.path.basename(weather_file_path)}")

    # Preprocess dataframes
    gen_df_processed = preprocess_generation_data(gen_df)
    weather_df_processed = preprocess_weather_data(weather_df)
    
    print("Cleaning and merging data...")
    
    # Merge, create sequences, and save
    merge_and_save_data(gen_df_processed, weather_df_processed)
