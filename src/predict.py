import os
import numpy as np
import pandas as pd
import joblib

# Mitigation playbooks for different attack categories
MITIGATION_PLAYBOOKS = {
    'BENIGN': {
        'status': 'safe',
        'title': 'Traffic Flow Normal',
        'description': 'No malicious pattern detected. The traffic conforms to standard benign profiles.',
        'actions': [
            'Continue standard network monitoring.',
            'Ensure intrusion detection systems (IDS) signatures are up to date.',
            'Perform routine log analysis for audit compliance.'
        ]
    },
    'SYN': {
        'status': 'danger',
        'title': 'TCP SYN Flood Attack Detected',
        'description': 'A high rate of TCP SYN connection requests without completing the handshake is trying to exhaust server resources.',
        'actions': [
            'Enable TCP SYN Cookies: Execute `sysctl -w net.ipv4.tcp_syncookies=1` on Linux hosts.',
            'Reduce SYN-ACK retry timeouts to free connection queues faster.',
            'Configure rate-limiting firewall rules: e.g., `iptables -A INPUT -p tcp --syn -m limit --limit 5/s --limit-burst 10 -j ACCEPT`.',
            'Deploy Anycast routing or cloud-based DDoS scrubbing (e.g., Cloudflare, Akamai).'
        ]
    },
    'UDP': {
        'status': 'danger',
        'title': 'UDP Flood Attack Detected',
        'description': 'A large volume of User Datagram Protocol (UDP) packets is being sent to random ports, overwhelming network capacity.',
        'actions': [
            'Block incoming UDP packets on unused or non-essential ports at the edge firewall.',
            'Rate-limit incoming UDP traffic at the border gateway routers.',
            'Implement DNS Response Rate Limiting (RRL) if DNS amplification is suspected.',
            'Verify server network interfaces are configured to drop ICMP Destination Unreachable packets to avoid CPU exhaustion.'
        ]
    },
    'LDAP': {
        'status': 'danger',
        'title': 'LDAP Reflection/Amplification Attack Detected',
        'description': 'Attackers are sending small LDAP queries with spoofed victim IPs, causing LDAP servers to flood the target with large responses.',
        'actions': [
            'Disable public-facing access to LDAP services (UDP/TCP ports 389 and 636).',
            'Configure network firewalls to drop LDAP queries originating from external sources.',
            'Coordinate with upstream service providers to implement BCP 38 / RFC 2827 ingress filtering to prevent IP spoofing.',
            'Apply rate limits to outbound UDP source-port 389 packets.'
        ]
    },
    'MSSQL': {
        'status': 'danger',
        'title': 'MSSQL Reflection Attack Detected',
        'description': 'Reflective attack exploiting the Microsoft SQL Server Resolution service (UDP 1434), generating high-volume UDP traffic.',
        'actions': [
            'Block access to MSSQL Server Resolution Service port (UDP 1434) from outside the local network.',
            'Ensure SQL databases are locked down and never exposed directly to the public internet.',
            'Implement firewall rules to rate-limit or block traffic from database IP ranges during anomaly windows.'
        ]
    },
    'NetBIOS': {
        'status': 'danger',
        'title': 'NetBIOS Reflection Attack Detected',
        'description': 'Reflective DDoS capitalizing on NetBIOS Name Service (NBNS) UDP port 137 queries to flood the target system.',
        'actions': [
            'Block NetBIOS-related ports (UDP 137, 138, and TCP 139) at the perimeter firewall.',
            'Disable NetBIOS over TCP/IP (NetBT) on host systems if not required.',
            'Ensure local network printers and file shares are not publicly accessible.'
        ]
    },
    'Portmap': {
        'status': 'danger',
        'title': 'Portmap / RPCBind Amplification Detected',
        'description': 'Exploits UDP port 111 to amplify traffic back to the victim machine via RPC mapping queries.',
        'actions': [
            'Restrict or completely block access to the Portmap service (UDP/TCP port 111) from external networks.',
            'Disable the rpcbind service on UNIX systems if it is not required.',
            'Implement ACLs (Access Control Lists) to restrict RPC requests only to trusted administrative subnets.'
        ]
    },
    'GENERIC_DDOS': {
        'status': 'danger',
        'title': 'DDoS Attack Detected',
        'description': 'Network anomaly indicates a Distributed Denial of Service (DDoS) traffic flow pattern.',
        'actions': [
            'Implement IP-based rate limiting on reverse proxies.',
            'Contact upstream ISP to request network traffic filtering or blackhole routing of attack targets.',
            'Verify server resource utilization (CPU, RAM, Connections) and increase socket limits.',
            'Apply web application firewall (WAF) rate limiting.'
        ]
    }
}

class DDoSDetector:
    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.load_models()

    def load_models(self):
        """Loads models, scalers, and encoders from pickle files."""
        try:
            self.best_config = joblib.load(os.path.join(self.models_dir, 'best_config_metadata.pkl'))
            self.binary_model = joblib.load(os.path.join(self.models_dir, 'best_binary_model.pkl'))
            self.multiclass_model = joblib.load(os.path.join(self.models_dir, 'best_multiclass_model.pkl'))
            
            # Load feature definitions
            self.all_features = joblib.load(os.path.join(self.models_dir, 'all_features_list.pkl'))
            self.selected_features = joblib.load(os.path.join(self.models_dir, 'selected_features_list.pkl'))
            
            # Load scalers
            self.scaler_full = joblib.load(os.path.join(self.models_dir, 'scaler_full.pkl'))
            self.scaler_selected = joblib.load(os.path.join(self.models_dir, 'scaler.pkl'))
            
            # Load label encoder
            self.label_encoder = joblib.load(os.path.join(self.models_dir, 'label_encoder.pkl'))
            
            self.models_loaded = True
            print("All detection models successfully loaded!")
        except Exception as e:
            self.models_loaded = False
            self.error_message = str(e)
            print(f"Error loading models in detector: {e}")

    def prepare_features(self, input_dict, feature_type, all_cols, scaler):
        """
        Pads missing features with neutral values (the feature's mean from the scaler)
        so that scaling works correctly even for manual forms with fewer inputs.
        """
        # Create a dataframe with a single row
        df_row = pd.DataFrame(index=[0])
        
        # Populate columns
        for idx, col in enumerate(all_cols):
            if col in input_dict:
                df_row[col] = float(input_dict[col])
            else:
                # If feature is missing, pad it with the scaler's mean.
                # When scaled, this turns into exactly 0.0 (neutral impact).
                if hasattr(scaler, 'mean_') and len(scaler.mean_) > idx:
                    df_row[col] = scaler.mean_[idx]
                else:
                    df_row[col] = 0.0
                    
        # Ensure order of columns matches the training features
        df_row = df_row[all_cols]
        
        # Scale
        scaled_features = scaler.transform(df_row)
        return scaled_features

    def predict_single(self, input_data):
        """
        Predicts single record flow.
        input_data: dict containing feature values (e.g., from web form)
        """
        if not self.models_loaded:
            raise RuntimeError(f"Models are not loaded. Reason: {self.error_message}")
            
        # Determine feature settings
        bin_feat_type = self.best_config['binary']['feature_type']
        multi_feat_type = self.best_config['multiclass']['feature_type']
        
        # Scale binary
        if bin_feat_type == 'Top Features':
            X_bin = self.prepare_features(input_data, 'selected', self.selected_features, self.scaler_selected)
        else:
            X_bin = self.prepare_features(input_data, 'full', self.all_features, self.scaler_full)
            
        # Scale multiclass
        if multi_feat_type == 'Top Features':
            X_multi = self.prepare_features(input_data, 'selected', self.selected_features, self.scaler_selected)
        else:
            X_multi = self.prepare_features(input_data, 'full', self.all_features, self.scaler_full)
            
        # 1. Binary prediction (Benign vs DDoS)
        bin_pred = int(self.binary_model.predict(X_bin)[0])
        
        # Calculate binary probability
        bin_prob = 1.0
        if hasattr(self.binary_model, "predict_proba"):
            bin_prob = float(self.binary_model.predict_proba(X_bin)[0][1])
        elif hasattr(self.binary_model, "decision_function"):
            # Normalize decision function to [0,1]
            dfunc = self.binary_model.decision_function(X_bin)[0]
            bin_prob = float(1 / (1 + np.exp(-dfunc))) # Sigmoid
            
        bin_conf = bin_prob if bin_pred == 1 else (1.0 - bin_prob)
        
        # 2. Multiclass prediction (Attack category)
        multi_pred_idx = self.multiclass_model.predict(X_multi)[0]
        multi_label = self.label_encoder.inverse_transform([multi_pred_idx])[0]
        
        multi_prob = 1.0
        if hasattr(self.multiclass_model, "predict_proba"):
            probs = self.multiclass_model.predict_proba(X_multi)[0]
            multi_prob = float(probs[multi_pred_idx])
            
        # If binary prediction says Benign, label it Benign
        final_prediction = "Benign Traffic" if bin_pred == 0 else "DDoS Attack"
        final_category = "BENIGN" if bin_pred == 0 else multi_label.upper()
        
        # Get mitigation playbook
        # Check if the exact final category has a playbook, else fall back to generic ddos
        mitigation = MITIGATION_PLAYBOOKS.get(final_category, MITIGATION_PLAYBOOKS['GENERIC_DDOS'])
        
        # If the label is Benign, but final category is something else (rare edge case), force BENIGN
        if bin_pred == 0:
            mitigation = MITIGATION_PLAYBOOKS['BENIGN']
            final_category = 'BENIGN'
            multi_prob = 1.0 - bin_prob
            
        result = {
            'classification': final_prediction,
            'is_attack': bin_pred == 1,
            'category': final_category,
            'confidence': float(bin_conf),
            'probability': float(bin_prob),
            'category_probability': float(multi_prob),
            'binary_model_used': f"{self.best_config['binary']['model_name']} ({bin_feat_type})",
            'multiclass_model_used': f"{self.best_config['multiclass']['model_name']} ({multi_feat_type})",
            'mitigation': mitigation
        }
        
        return result

    def predict_batch(self, filepath):
        """
        Predicts on an uploaded CSV file.
        Returns a DataFrame with results added.
        """
        if not self.models_loaded:
            raise RuntimeError(f"Models are not loaded. Reason: {self.error_message}")
            
        # Read the file
        df_batch = pd.read_csv(filepath)
        
        # Standardize column headers
        import preprocessing
        df_batch = preprocessing.standardize_columns(df_batch)
        
        # Pre-process rows (handle NaN and infinite values)
        df_clean = df_batch.copy()
        df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
        # We fill NaNs with 0 to keep the same row count
        df_clean.fillna(0, inplace=True)
        
        bin_feat_type = self.best_config['binary']['feature_type']
        multi_feat_type = self.best_config['multiclass']['feature_type']
        
        # Prepare inputs for binary and multiclass
        # 1. Scale Binary
        if bin_feat_type == 'Top Features':
            features_to_use = self.selected_features
            scaler = self.scaler_selected
        else:
            features_to_use = self.all_features
            scaler = self.scaler_full
            
        # Create scaled array
        X_bin = np.zeros((len(df_clean), len(features_to_use)))
        for idx, col in enumerate(features_to_use):
            if col in df_clean.columns:
                X_bin[:, idx] = df_clean[col].astype(float)
            else:
                if hasattr(scaler, 'mean_') and len(scaler.mean_) > idx:
                    X_bin[:, idx] = scaler.mean_[idx]
        X_bin_scaled = scaler.transform(X_bin)
        
        # 2. Scale Multiclass
        if multi_feat_type == 'Top Features':
            features_to_use_m = self.selected_features
            scaler_m = self.scaler_selected
        else:
            features_to_use_m = self.all_features
            scaler_m = self.scaler_full
            
        X_multi = np.zeros((len(df_clean), len(features_to_use_m)))
        for idx, col in enumerate(features_to_use_m):
            if col in df_clean.columns:
                X_multi[:, idx] = df_clean[col].astype(float)
            else:
                if hasattr(scaler_m, 'mean_') and len(scaler_m.mean_) > idx:
                    X_multi[:, idx] = scaler_m.mean_[idx]
        X_multi_scaled = scaler_m.transform(X_multi)
        
        # Make predictions
        preds_bin = self.binary_model.predict(X_bin_scaled)
        
        # Binary Probabilities
        if hasattr(self.binary_model, "predict_proba"):
            probs_bin = self.binary_model.predict_proba(X_bin_scaled)[:, 1]
        elif hasattr(self.binary_model, "decision_function"):
            dfunc = self.binary_model.decision_function(X_bin_scaled)
            probs_bin = 1 / (1 + np.exp(-dfunc))
        else:
            probs_bin = preds_bin.astype(float)
            
        # Multiclass predictions
        preds_multi_enc = self.multiclass_model.predict(X_multi_scaled)
        preds_multi = self.label_encoder.inverse_transform(preds_multi_enc)
        
        # Compile results
        results = []
        for i in range(len(df_batch)):
            is_attack = int(preds_bin[i]) == 1
            prob = float(probs_bin[i])
            conf = prob if is_attack else (1.0 - prob)
            
            final_pred = "DDoS Attack" if is_attack else "Benign Traffic"
            final_cat = preds_multi[i].upper() if is_attack else "BENIGN"
            
            results.append({
                'Index': i + 1,
                'Classification': final_pred,
                'Attack Category': final_cat,
                'Confidence Score': f"{conf:.2%}",
                'Probability Score': f"{prob:.4f}"
            })
            
        return pd.DataFrame(results)

if __name__ == "__main__":
    # Test execution
    detector = DDoSDetector()
    if detector.models_loaded:
        test_input = {
            'Destination Port': 80,
            'Flow Duration': 500,
            'Total Fwd Packets': 150,
            'Total Backward Packets': 0,
            'Fwd Packet Length Max': 512,
            'Fwd Packet Length Mean': 512,
            'Bwd Packet Length Max': 0,
            'Bwd Packet Length Mean': 0,
            'Flow Bytes/s': 76800.0,
            'Flow Packets/s': 300.0,
            'SYN Flag Count': 0,
            'ACK Flag Count': 0
        }
        res = detector.predict_single(test_input)
        print("Prediction test result:")
        print(res)
    else:
        print("Model file not loaded, train first.")
