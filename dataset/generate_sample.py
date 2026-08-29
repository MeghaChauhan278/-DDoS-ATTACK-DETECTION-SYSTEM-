import os
import pandas as pd
import numpy as np

def generate_synthetic_ddos_data(output_path='dataset/CICDDoS2019_sample.csv', n_samples=10000):
    """
    Generates a realistic mock dataset matching the features and distributions 
    found in the CICDDoS2019 dataset for training and demonstration purposes.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    np.random.seed(42)
    
    # Define attack categories and their sample ratios
    categories = ['BENIGN', 'SYN', 'UDP', 'LDAP', 'MSSQL', 'NetBIOS', 'Portmap']
    ratios = [0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    
    samples_per_category = [int(n_samples * r) for r in ratios]
    
    dfs = []
    
    for cat, count in zip(categories, samples_per_category):
        data = {}
        
        # 1. Destination Port
        if cat == 'BENIGN':
            # Benign uses standard ports like 80, 443, 53, 8080, or random high ports
            data['Destination Port'] = np.random.choice([80, 443, 53, 8080, 22, 123] + list(range(49152, 65535)), size=count)
        elif cat == 'SYN':
            data['Destination Port'] = np.random.choice([80, 443, 8080], size=count)
        elif cat == 'LDAP':
            data['Destination Port'] = np.random.choice([389, 636], size=count)
        elif cat == 'MSSQL':
            data['Destination Port'] = np.random.choice([1433], size=count)
        elif cat == 'NetBIOS':
            data['Destination Port'] = np.random.choice([137, 138, 139], size=count)
        elif cat == 'Portmap':
            data['Destination Port'] = np.random.choice([111], size=count)
        else: # UDP
            data['Destination Port'] = np.random.randint(1024, 65535, size=count)
            
        # 2. Flow Duration (microseconds)
        if cat == 'BENIGN':
            data['Flow Duration'] = np.random.exponential(scale=1000000, size=count).astype(int) + 100
        else:
            dur1 = np.random.randint(1, 100, size=int(count * 0.7))
            dur2 = np.random.randint(1000000, 50000000, size=count - int(count * 0.7))
            data['Flow Duration'] = np.concatenate([dur1, dur2])
            
        # 3. Total Fwd Packets & Total Backward Packets
        if cat == 'BENIGN':
            data['Total Fwd Packets'] = np.random.randint(1, 100, size=count)
            data['Total Backward Packets'] = data['Total Fwd Packets'] + np.random.randint(-5, 5, size=count)
            data['Total Backward Packets'] = np.clip(data['Total Backward Packets'], 1, None)
        else:
            # DDoS has asymmetrical packets
            data['Total Fwd Packets'] = np.random.randint(50, 1000, size=count)
            data['Total Backward Packets'] = np.random.randint(0, 10, size=count)
            
        # 4. Fwd/Bwd Packet Lengths
        if cat == 'BENIGN':
            data['Fwd Packet Length Max'] = np.random.randint(64, 1500, size=count)
            data['Fwd Packet Length Mean'] = data['Fwd Packet Length Max'] * np.random.uniform(0.1, 0.8, size=count)
            data['Bwd Packet Length Max'] = np.random.randint(64, 1500, size=count)
            data['Bwd Packet Length Mean'] = data['Bwd Packet Length Max'] * np.random.uniform(0.1, 0.8, size=count)
        else:
            # Attacks have very uniform packet lengths (often payload size is identical)
            if cat == 'SYN':
                data['Fwd Packet Length Max'] = np.random.choice([0, 40, 60], size=count)
            elif cat == 'UDP':
                data['Fwd Packet Length Max'] = np.random.choice([512, 1024, 1400], size=count)
            else:
                data['Fwd Packet Length Max'] = np.random.choice([250, 500, 1000], size=count)
            data['Fwd Packet Length Mean'] = data['Fwd Packet Length Max']
            data['Bwd Packet Length Max'] = np.zeros(count)
            data['Bwd Packet Length Mean'] = np.zeros(count)
            
        # 5. Flow Bytes/s & Flow Packets/s
        durations_sec = np.maximum(data['Flow Duration'] / 1000000.0, 0.000001)
        total_fwd_len = data['Total Fwd Packets'] * data['Fwd Packet Length Mean']
        total_bwd_len = data['Total Backward Packets'] * data['Bwd Packet Length Mean']
        total_bytes = total_fwd_len + total_bwd_len
        total_pkts = data['Total Fwd Packets'] + data['Total Backward Packets']
        
        data['Flow Bytes/s'] = total_bytes / durations_sec
        data['Flow Packets/s'] = total_pkts / durations_sec
        
        # Add flags
        if cat == 'SYN':
            data['SYN Flag Count'] = np.ones(count, dtype=int)
            data['ACK Flag Count'] = np.zeros(count, dtype=int)
        elif cat == 'BENIGN':
            data['SYN Flag Count'] = np.random.choice([0, 1], p=[0.9, 0.1], size=count)
            data['ACK Flag Count'] = np.random.choice([0, 1], p=[0.2, 0.8], size=count)
        else:
            data['SYN Flag Count'] = np.zeros(count, dtype=int)
            data['ACK Flag Count'] = np.zeros(count, dtype=int)
            
        # Add Label
        data['Label'] = [cat] * count
        
        # Add 15 other standard columns found in CICDDoS2019 to simulate the full feature list
        for i in range(1, 16):
            col_name = f'Flow IAT Mean_{i}' if i > 1 else 'Flow IAT Mean'
            if cat == 'BENIGN':
                data[col_name] = np.random.exponential(scale=50000, size=count)
            else:
                data[col_name] = np.random.exponential(scale=100, size=count)
                
        for i in range(1, 16):
            col_name = f'Fwd IAT Mean_{i}' if i > 1 else 'Fwd IAT Mean'
            if cat == 'BENIGN':
                data[col_name] = np.random.exponential(scale=40000, size=count)
            else:
                data[col_name] = np.random.exponential(scale=80, size=count)
                
        df_cat = pd.DataFrame(data)
        dfs.append(df_cat)
        
    df_all = pd.concat(dfs, ignore_index=True)
    df_all = df_all.sample(frac=1).reset_index(drop=True)  # Shuffle
    
    # Save to file
    df_all.to_csv(output_path, index=False)
    print(f"Successfully generated synthetic dataset at: {output_path} with {len(df_all)} rows.")
    return df_all

if __name__ == "__main__":
    generate_synthetic_ddos_data()
