# CICDDoS2019 Dataset Instructions

The official CICDDoS2019 dataset is provided by the Canadian Institute for Cybersecurity (UNB). Due to its large size (multiple gigabytes), you must download the files and place them in this folder.

## How to Download

1. Visit the official UNB dataset page:
   [CICDDoS2019 Dataset Page](https://www.unb.ca/cic/datasets/ddos-2019.html)
2. Download the CSV files (specifically the preprocessed CSV flows).
3. Alternatively, you can use a smaller sampled version from Kaggle:
   - Search for "CICDDoS2019" on Kaggle and download any subset.
4. Extract and place one or more of the CSV files (e.g., `LDAP.csv`, `MSSQL.csv`, `Syn.csv`, `UDP.csv`, etc.) directly into this folder:
   `DDoS-Attack-Detection/dataset/`

## Requirements
- The preprocessing pipeline will automatically scan this folder, find all `.csv` files, and merge them.
- Make sure at least one CSV file exists in this directory before running `src/train_model.py`.
- If you just want a quick test, you can download a small sample CSV (e.g., 50MB) and rename/place it here.
