import os
import glob
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Standardized feature list for manual prediction and models
SELECTED_FEATURES = [
    'Destination Port',
    'Flow Duration',
    'Total Fwd Packets',
    'Total Backward Packets',
    'Fwd Packet Length Max',
    'Fwd Packet Length Mean',
    'Bwd Packet Length Max',
    'Bwd Packet Length Mean',
    'Flow Bytes/s',
    'Flow Packets/s',
    'SYN Flag Count',
    'ACK Flag Count'
]

# Map of common column name variations in CICDDoS2019/CICIDS datasets
COLUMN_MAPPING = {
    'dst port': 'Destination Port',
    'destination port': 'Destination Port',
    'flow duration': 'Flow Duration',
    'total fwd packets': 'Total Fwd Packets',
    'tot fwd pkts': 'Total Fwd Packets',
    'total backward packets': 'Total Backward Packets',
    'tot bwd pkts': 'Total Backward Packets',
    'fwd packet length max': 'Fwd Packet Length Max',
    'fwd pkt len max': 'Fwd Packet Length Max',
    'fwd packet length mean': 'Fwd Packet Length Mean',
    'fwd pkt len mean': 'Fwd Packet Length Mean',
    'bwd packet length max': 'Bwd Packet Length Max',
    'bwd pkt len max': 'Bwd Packet Length Max',
    'bwd packet length mean': 'Bwd Packet Length Mean',
    'bwd pkt len mean': 'Bwd Packet Length Mean',
    'flow bytes/s': 'Flow Bytes/s',
    'flow packets/s': 'Flow Packets/s',
    'flow pkts/s': 'Flow Packets/s',
    'syn flag count': 'SYN Flag Count',
    'syn flag cnt': 'SYN Flag Count',
    'ack flag count': 'ACK Flag Count',
    'ack flag cnt': 'ACK Flag Count',
    'label': 'Label'
}

def get_csv_files(dataset_dir='dataset'):
    """Finds all CSV files in the dataset directory."""
    search_path = os.path.join(dataset_dir, '*.csv')
    csv_files = glob.glob(search_path)
    return csv_files

def standardize_columns(df):
    """Strips whitespace, converts to lowercase, and maps column names to standard names."""
    # Strip whitespace
    df.columns = df.columns.str.strip()
    # Create mapping dictionary for current columns
    rename_dict = {}
    for col in df.columns:
        col_lower = col.lower()
        if col_lower in COLUMN_MAPPING:
            rename_dict[col] = COLUMN_MAPPING[col_lower]
    
    df.rename(columns=rename_dict, inplace=True)
    return df

def clean_data(df):
    """Cleans NaNs, infinite values, and duplicate rows."""
    print("Initial shape:", df.shape)
    
    # Drop completely empty columns
    df.dropna(how='all', axis=1, inplace=True)
    
    # Replace inf and -inf with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # Drop rows with NaN values in any column
    df.dropna(axis=0, how='any', inplace=True)
    
    # Remove duplicate rows
    df.drop_duplicates(inplace=True)
    
    print("Cleaned shape:", df.shape)
    return df

def preprocess_dataset(dataset_dir='dataset', sample_limit=None):
    """
    Loads all CSV files in the dataset directory, cleans them, standardizes columns,
    and returns features and labels for both binary and multi-class classification.
    """
    csv_files = get_csv_files(dataset_dir)
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in the '{dataset_dir}/' folder. "
            f"Please download the official CICDDoS2019 dataset and place the CSV files inside 'DDoS-Attack-Detection/dataset/'."
        )
    
    print(f"Found {len(csv_files)} CSV files. Merging...")
    
    df_list = []
    for f in csv_files:
        print(f"Reading {f}...")
        # To avoid high memory consumption, read in chunks if files are large or limit rows
        try:
            # We check file size. If it's huge, we warn or sample.
            chunk_size = 50000
            chunks = []
            for chunk in pd.read_csv(f, chunksize=chunk_size, low_memory=False):
                # Clean columns of chunk
                chunk = standardize_columns(chunk)
                chunks.append(chunk)
                # If we have reached a sample limit, stop
                if sample_limit and sum(len(c) for c in chunks) >= sample_limit:
                    break
            df_file = pd.concat(chunks, ignore_index=True)
            df_list.append(df_file)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    df = pd.concat(df_list, ignore_index=True)
    
    # Clean data
    df = clean_data(df)
    
    # Check if 'Label' is present
    if 'Label' not in df.columns:
        raise KeyError("Target 'Label' column not found in dataset files.")
    
    # Clean Label text values
    df['Label'] = df['Label'].astype(str).str.strip()
    
    # Create labels
    # 1. Binary labels: Benign (0) vs Attack (1)
    # The label for benign traffic is usually "BENIGN" or "Benign"
    df['Binary_Label'] = df['Label'].apply(lambda x: 0 if x.upper() == 'BENIGN' else 1)
    
    # 2. Multi-class labels
    df['Multiclass_Label'] = df['Label']
    
    # Extract feature columns
    # We drop metadata columns that shouldn't be used in training to prevent overfitting/leakage
    meta_cols = ['Flow ID', 'Source IP', 'Source Port', 'Destination IP', 'Timestamp', 'Label', 'Binary_Label', 'Multiclass_Label']
    feature_cols = [col for col in df.columns if col not in meta_cols]
    
    # Ensure all feature columns are numeric
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Drop any feature columns that became completely NaN or have zero variance
    df.dropna(how='all', axis=1, inplace=True)
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    # Remove columns with constant values (zero variance)
    non_constant_cols = [col for col in feature_cols if df[col].nunique() > 1]
    feature_cols = non_constant_cols
    
    X = df[feature_cols]
    y_bin = df['Binary_Label']
    y_multi = df['Multiclass_Label']
    
    print(f"Total processed features: {len(feature_cols)}")
    print(f"Binary class distribution: {y_bin.value_counts().to_dict()}")
    print(f"Multi-class distribution: {y_multi.value_counts().to_dict()}")
    
    return X, y_bin, y_multi, df

def prepare_and_save_data(dataset_dir='dataset', models_dir='models', sample_limit=100000):
    """
    Runs the preprocessing, splits data, performs feature selection, scales, 
    and saves scaler and label encoders.
    """
    os.makedirs(models_dir, exist_ok=True)
    
    # Preprocess
    X, y_bin, y_multi, df = preprocess_dataset(dataset_dir, sample_limit=sample_limit)
    
    # Train-test split
    # Since we have two targets, we'll split based on multiclass labels for stratified split
    X_train, X_test, y_train_bin, y_test_bin, y_train_multi, y_test_multi = train_test_split(
        X, y_bin, y_multi, test_size=0.2, random_state=42, stratify=y_multi
    )
    
    # Fit and save Label Encoder for Multi-class
    le = LabelEncoder()
    y_train_multi_enc = le.fit_transform(y_train_multi)
    y_test_multi_enc = le.transform(y_test_multi)
    joblib.dump(le, os.path.join(models_dir, 'label_encoder.pkl'))
    print("Saved label_encoder.pkl")
    
    # Scale full features
    scaler_full = StandardScaler()
    X_train_scaled = scaler_full.fit_transform(X_train)
    X_test_scaled = scaler_full.transform(X_test)
    joblib.dump(scaler_full, os.path.join(models_dir, 'scaler_full.pkl'))
    print("Saved scaler_full.pkl")
    
    # Identify which of our SELECTED_FEATURES are available in X
    available_selected_features = [col for col in SELECTED_FEATURES if col in X.columns]
    print(f"Available selected features: {available_selected_features}")
    
    # Scaler for selected features (top features)
    scaler_selected = StandardScaler()
    X_train_sel = X_train[available_selected_features]
    X_test_sel = X_test[available_selected_features]
    
    X_train_sel_scaled = scaler_selected.fit_transform(X_train_sel)
    X_test_sel_scaled = scaler_selected.transform(X_test_sel)
    joblib.dump(scaler_selected, os.path.join(models_dir, 'scaler.pkl'))
    print("Saved scaler.pkl (for top features)")
    
    # Save the feature lists
    joblib.dump(list(X.columns), os.path.join(models_dir, 'all_features_list.pkl'))
    joblib.dump(available_selected_features, os.path.join(models_dir, 'selected_features_list.pkl'))
    
    # Return everything for training script
    data = {
        'X_train_full': X_train_scaled,
        'X_test_full': X_test_scaled,
        'X_train_sel': X_train_sel_scaled,
        'X_test_sel': X_test_sel_scaled,
        'y_train_bin': y_train_bin.values,
        'y_test_bin': y_test_bin.values,
        'y_train_multi': y_train_multi_enc,
        'y_test_multi': y_test_multi_enc,
        'all_features': list(X.columns),
        'selected_features': available_selected_features,
        'classes': le.classes_,
        'df_sample': df.sample(min(1000, len(df)), random_state=42) # For plotting/EDA
    }
    return data

if __name__ == "__main__":
    # Test execution
    try:
        data = prepare_and_save_data()
        print("Preprocessing test completed successfully!")
    except FileNotFoundError as e:
        print("\n" + "="*80)
        print("DATASET ERROR:")
        print(e)
        print("="*80 + "\n")
