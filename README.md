# DDoS Attack Detection using Machine Learning

A professional, modular machine learning system built to detect and classify Distributed Denial of Service (DDoS) network flows using the benchmark **CICDDoS2019** dataset. Developed for B.Tech Computer Science (Cybersecurity) capstone project submission.

---

## 📌 Project Overview
Distributed Denial of Service (DDoS) attacks represent a severe threat to network availability. Modern DDoS attacks exploit reflection vectors (e.g., LDAP, MSSQL, Portmap) and protocol anomalies (e.g., SYN Floods) to exhaust system resources or saturate bandwidth. 

This project implements an end-to-end Machine Learning pipeline that classifies network traffic flows. It evaluates multiple supervised learning classifiers, implements automated feature engineering/scaling, runs hyperparameter tuning, validates models using cross-validation, explains decision logic using Permutation Feature Importance, and recommends cyber incident response mitigation playbooks in a Flask web interface.

---

## 🎯 Objectives
- **Data Engineering**: Process raw network flow records, clean infinity/NaN anomalies, standardise headers, and perform stratified data splitting.
- **Dimensionality Reduction**: Map and select the top 12 highly predictive features (e.g., ports, flow durations, flag counts) to enable lightweight real-time classification.
- **Dual Classification**:
  - **Binary**: Classify traffic as `Benign` vs. `DDoS Attack`.
  - **Multi-class**: Classify specific attack types (`SYN`, `UDP`, `LDAP`, `MSSQL`, `NetBIOS`, `Portmap`).
- **Explainable AI (XAI)**: Quantify features' significance using Permutation Feature Importance.
- **Visual Analytics**: Generate evaluation plots (ROC-AUC, Precision-Recall, Confusion Matrices, Learning Curves).
- **Incident Response**: Match detected attacks with tailored cybersecurity mitigation playbooks.

---

## ⚙️ Technology Stack
- **Programming Language**: Python 3.11+
- **Machine Learning**: Scikit-Learn, Joblib, (XGBoost & LightGBM supported)
- **Data Analysis**: Pandas, NumPy
- **Visualizations**: Matplotlib, Seaborn
- **Web Application**: Flask (Python backend)
- **Front-End UI**: Bootstrap 5, Bootstrap Icons, Vanilla CSS (Custom dark theme)
- **Development Tool**: VS Code / Jupyter Notebook

---

## 📂 Project Structure
```text
DDoS-Attack-Detection/
│
├── dataset/
│   ├── README.md               # Guide to download official CSVs
│   └── generate_sample.py      # Script to generate mock data for local testing
│
├── notebooks/
│   └── EDA.ipynb               # Jupyter Notebook for exploratory data analysis
│
├── models/
│   ├── best_binary_model.pkl   # Fitted binary classification model
│   ├── best_multiclass_model.pkl # Fitted multiclass classification model
│   ├── scaler.pkl              # Fitted Standard Scaler (12 features)
│   ├── scaler_full.pkl         # Fitted Standard Scaler (All features)
│   ├── label_encoder.pkl       # Fitted Multiclass label encoder
│   ├── comparison_results.csv  # Model comparison table
│   └── tuning_cv_results.pkl   # CV and GridSearch results
│
├── static/
│   ├── css/
│   │   └── styles.css          # Custom dark cyber-themed stylesheet
│   └── images/                 # Automatically generated evaluation charts
│       ├── confusion_matrix_binary.png
│       ├── confusion_matrix_multiclass.png
│       ├── roc_pr_binary.png
│       ├── feature_importance.png
│       ├── model_comparison.png
│       └── learning_curve.png
│
├── templates/
│   ├── base.html               # Base layout template
│   ├── index.html              # Dashboard homepage (comparison table & plots)
│   ├── predict.html            # Manual & batch prediction form page
│   ├── result.html             # Classification results and mitigations
│   ├── about.html              # Explanatory system architecture page
│   └── setup.html              # Offline warning wizard page
│
├── src/
│   ├── preprocessing.py        # Data cleaning, column mapping, scaling
│   ├── train_model.py          # Multiclass model training, GridSearchCV, CV
│   ├── evaluate.py             # Evaluation plotting scripts
│   └── predict.py              # Single and batch inference class
│
├── app.py                      # Flask main server application
├── requirements.txt            # Package dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Git patterns to exclude
```

---

## 🛠️ Installation & Running Guide

### 1. Clone & Set Up Workspace
```bash
# Navigate to project root folder
cd c:/desktop/Desktop/DDoS-Attack-Detection
```

### 2. Install Dependencies
Create a virtual environment and install the required dependencies:
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Load or Generate Dataset
To train the system, you must have CSV dataset files in the `dataset/` directory.

- **Option A (Official Dataset)**: Download the official preprocessed CSV files from the [Canadian Institute for Cybersecurity (UNB)](https://www.unb.ca/cic/datasets/ddos-2019.html) and place the CSVs inside the `dataset/` folder.
- **Option B (Sample Dataset)**: For immediate local demonstration, run the utility script to generate a high-fidelity synthetic CSV matching the official dataset feature profiles:
  ```bash
  python dataset/generate_sample.py
  ```

### 4. Execute the ML Pipeline
Run the preprocessing, training, and evaluation scripts to train models and output the chart assets:
```bash
# Preprocess and train models (compares LR, DT, RF, KNN, NB, SVM, GB, XGBoost)
python src/train_model.py

# Generate evaluation charts (confusion matrices, ROC curves, feature importance)
python src/evaluate.py
```

### 5. Start the Web Server
Launch the Flask application:
```bash
python app.py
```
Open a browser and navigate to `http://127.0.0.1:5000/`.

---

## 🔄 Project Workflow
```mermaid
flowchart TD
    A[Raw Network Traffic CSVs] -->|Merge & Clean| B[preprocessing.py]
    B -->|Impute NaN / Inf| C[Data Splitting]
    C -->|80% Train Set| D[train_model.py]
    C -->|20% Test Set| E[evaluate.py]
    
    D -->|Train Models| F[Algorithm Comparisons]
    F -->|Select Best Binary & Multi-class| G[Save joblib pickles]
    
    E -->|Permutation Feature Importance| H[XAI Visualization]
    E -->|ROC & Confusion Matrices| I[Save plots to static/images/]
    
    G -->|Load Pickles| J[app.py Flask Server]
    J -->|Manual Form Input / CSV Upload| K[predict.py Inference]
    K -->|Classification Output| L[result.html Dashboard]
    L -->|If Attack Detected| M[Cybersecurity Mitigation Playbooks]
```

---

## 🛡️ Cybersecurity Mitigation Playbooks
When a DDoS attack is flagged, the system displays customized network administration recommendations:
- **TCP SYN Flood**: Recommends enabling SYN cookies (`sysctl -w net.ipv4.tcp_syncookies=1`), modifying SYN retry limiters, and implementing rate limits on border firewalls.
- **UDP Flood**: Suggests closing unnecessary UDP ports, and applying rate limits at gateway routers.
- **Reflection Attacks (LDAP/MSSQL/NetBIOS/Portmap)**: Advisory to disable public access to UDP port 389/1434/137/111, configure IP ACL filters, and request BCP-38 ingress filters from upstream ISPs.

---

## 🔮 Future Scope
- **Deep Learning Integration**: Implementing recurrent architectures like LSTMs or Gated Recurrent Units (GRUs) to analyze sequence-based packet flows over time rather than isolated statistics.
- **Online Learning (Real-time update)**: Integrating progressive training models like Hoeffding Trees to update network profiles dynamically without retraining from scratch.
- **Software-Defined Networking (SDN)**: Connecting the Flask interface directly to an OpenFlow controller (e.g., Ryu, Floodlight) to execute automated firewall drops of malicious MAC/IP endpoints upon classification.

---

## 📚 References
1. Sharafaldin, I., Lashkari, A. H., Hakak, S., & Ghorbani, A. A. (2019). **Developing Realistic DDoS Attack Dataset**. *International Conference on Complexity, Future Information Systems and Risk (COMPLEXIS)*.
2. Canadian Institute for Cybersecurity. **CICDDoS2019 Dataset**. University of New Brunswick (UNB).
3. Pedregosa, F., et al. (2011). **Scikit-learn: Machine Learning in Python**. *Journal of Machine Learning Research*.
