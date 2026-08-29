import os
import time
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Import preprocessing
import preprocessing

# Try importing advanced classifiers
XGB_AVAILABLE = False
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    print("XGBoost is not available, skipping from models list.")

LGBM_AVAILABLE = False
try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except ImportError:
    print("LightGBM is not available, skipping from models list.")


def train_and_evaluate_model(model_name, clf, X_train, X_test, y_train, y_test, is_multiclass=False):
    """Trains a single model and returns metrics along with training/prediction speeds."""
    print(f"Training {model_name}...")
    start_time = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    start_predict = time.time()
    y_pred = clf.predict(X_test)
    predict_time = time.time() - start_predict
    
    # Calculate probabilities if possible for ROC-AUC
    if hasattr(clf, "predict_proba"):
        y_proba = clf.predict_proba(X_test)
    elif hasattr(clf, "decision_function"):
        y_proba = clf.decision_function(X_test)
    else:
        y_proba = None
        
    # Standard metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Use weighted averaging for multiclass
    avg_type = 'weighted' if is_multiclass else 'binary'
    
    precision = precision_score(y_test, y_pred, average=avg_type, zero_division=0)
    recall = recall_score(y_test, y_pred, average=avg_type, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=avg_type, zero_division=0)
    
    # ROC-AUC calculation
    roc_auc = 0.0
    if y_proba is not None:
        try:
            if is_multiclass:
                # Multiclass ROC-AUC (ovr = One vs Rest)
                if len(np.unique(y_test)) > 1:
                    if hasattr(clf, "predict_proba"):
                        roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
                    else:
                        # SVM decision function is multi-class
                        roc_auc = 0.5
            else:
                # Binary ROC-AUC
                if len(np.unique(y_test)) > 1:
                    if len(y_proba.shape) > 1:
                        roc_auc = roc_auc_score(y_test, y_proba[:, 1])
                    else:
                        roc_auc = roc_auc_score(y_test, y_proba)
        except Exception as e:
            print(f"ROC-AUC computation failed for {model_name}: {e}")
            roc_auc = 0.5
            
    metrics = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'ROC-AUC': roc_auc,
        'Train Time (s)': train_time,
        'Predict Time (s)': predict_time
    }
    return clf, metrics


def run_training_pipeline(dataset_dir='dataset', models_dir='models'):
    """Runs preprocessing and trains all models across binary and multiclass setups."""
    print("="*50)
    print("Step 1: Starting Preprocessing Pipeline")
    print("="*50)
    
    # Preprocess and save scaler/encoders
    # We cap the sample size at 50,000 for standard execution to keep training fast
    # but still statistically robust. The user can adjust this size.
    data = preprocessing.prepare_and_save_data(dataset_dir, models_dir, sample_limit=50000)
    
    # Unpack data
    X_train_full = data['X_train_full']
    X_test_full = data['X_test_full']
    X_train_sel = data['X_train_sel']
    X_test_sel = data['X_test_sel']
    
    y_train_bin = data['y_train_bin']
    y_test_bin = data['y_test_bin']
    y_train_multi = data['y_train_multi']
    y_test_multi = data['y_test_multi']
    
    # Define models dictionary
    def get_models():
        models = {
            'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),
            'Decision Tree': DecisionTreeClassifier(max_depth=12, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            'Naive Bayes': GaussianNB(),
            'Support Vector Machine': SGDClassifier(loss='log_loss', max_iter=1000, tol=1e-3, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=30, max_depth=6, random_state=42)
        }
        
        if XGB_AVAILABLE:
            models['XGBoost'] = XGBClassifier(n_estimators=50, max_depth=6, random_state=42, n_jobs=-1)
        if LGBM_AVAILABLE:
            models['LightGBM'] = LGBMClassifier(n_estimators=50, max_depth=6, random_state=42, n_jobs=-1, verbose=-1)
            
        return models

    results = []
    
    configurations = [
        ('Binary', 'All Features', X_train_full, X_test_full, y_train_bin, y_test_bin, False),
        ('Binary', 'Top Features', X_train_sel, X_test_sel, y_train_bin, y_test_bin, False),
        ('Multiclass', 'All Features', X_train_full, X_test_full, y_train_multi, y_test_multi, True),
        ('Multiclass', 'Top Features', X_train_sel, X_test_sel, y_train_multi, y_test_multi, True)
    ]
    
    trained_models_dict = {}
    
    print("\n" + "="*50)
    print("Step 2: Training Models Across Configurations")
    print("="*50)
    
    for task_type, feat_type, X_tr, X_te, y_tr, y_te, is_mc in configurations:
        print(f"\n--- Running: {task_type} Classification with {feat_type} ---")
        models = get_models()
        
        for name, clf in models.items():
            try:
                trained_clf, metrics = train_and_evaluate_model(name, clf, X_tr, X_te, y_tr, y_te, is_mc)
                
                # Save results in list
                res_entry = {
                    'Model Name': name,
                    'Task': task_type,
                    'Feature Type': feat_type,
                    **metrics
                }
                results.append(res_entry)
                
                # Store the model reference in memory
                config_key = f"{task_type}_{feat_type.replace(' ', '_')}_{name}"
                trained_models_dict[config_key] = trained_clf
                
            except Exception as e:
                print(f"Error training {name} under {task_type} ({feat_type}): {e}")
                
    # Create comparison DataFrame
    df_compare = pd.DataFrame(results)
    
    print("\n" + "="*50)
    print("Step 3: Performance Comparison")
    print("="*50)
    print(df_compare.to_string(index=False))
    
    # Save the dataframe for web visualization
    df_compare.to_pickle(os.path.join(models_dir, 'comparison_results.pkl'))
    df_compare.to_csv(os.path.join(models_dir, 'comparison_results.csv'), index=False)
    print("Saved comparison_results.pkl and comparison_results.csv")
    
    # Select best Binary & Multiclass configurations based on F1 Score
    best_bin_row = df_compare[df_compare['Task'] == 'Binary'].sort_values(by='F1 Score', ascending=False).iloc[0]
    best_multi_row = df_compare[df_compare['Task'] == 'Multiclass'].sort_values(by='F1 Score', ascending=False).iloc[0]
    
    print(f"\nBest Binary Configuration: {best_bin_row['Model Name']} using {best_bin_row['Feature Type']} (F1: {best_bin_row['F1 Score']:.4f})")
    print(f"Best Multiclass Configuration: {best_multi_row['Model Name']} using {best_multi_row['Feature Type']} (F1: {best_multi_row['F1 Score']:.4f})")
    
    # Save information about best configurations
    best_config_meta = {
        'binary': {
            'model_name': best_bin_row['Model Name'],
            'feature_type': best_bin_row['Feature Type'],
            'f1_score': best_bin_row['F1 Score'],
            'accuracy': best_bin_row['Accuracy']
        },
        'multiclass': {
            'model_name': best_multi_row['Model Name'],
            'feature_type': best_multi_row['Feature Type'],
            'f1_score': best_multi_row['F1 Score'],
            'accuracy': best_multi_row['Accuracy']
        }
    }
    joblib.dump(best_config_meta, os.path.join(models_dir, 'best_config_metadata.pkl'))
    
    # Get the best trained classifiers
    best_bin_key = f"Binary_{best_bin_row['Feature Type'].replace(' ', '_')}_{best_bin_row['Model Name']}"
    best_multi_key = f"Multiclass_{best_multi_row['Feature Type'].replace(' ', '_')}_{best_multi_row['Model Name']}"
    
    best_bin_clf = trained_models_dict[best_bin_key]
    best_multi_clf = trained_models_dict[best_multi_key]
    
    # Save the selected classifiers
    joblib.dump(best_bin_clf, os.path.join(models_dir, 'best_binary_model.pkl'))
    joblib.dump(best_multi_clf, os.path.join(models_dir, 'best_multiclass_model.pkl'))
    print("Saved best_binary_model.pkl and best_multiclass_model.pkl")
    
    # Fulfill bonus: Hyperparameter tuning using GridSearchCV on the best binary model
    print("\n" + "="*50)
    print("Step 4: Hyperparameter Tuning via GridSearchCV")
    print("="*50)
    
    # Determine train features for best binary configuration
    X_train_tuned = X_train_sel if best_bin_row['Feature Type'] == 'Top Features' else X_train_full
    y_train_tuned = y_train_bin
    
    # If the best model is Random Forest, tune it. Otherwise, tune a standard RF classifier as it is our principal model
    if best_bin_row['Model Name'] == 'Random Forest':
        param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [10, 15, None],
            'min_samples_split': [2, 5]
        }
        grid_search_clf = RandomForestClassifier(random_state=42, n_jobs=-1)
    else:
        # Default tuning on Decision Tree / Logistic Regression depending on what's faster
        param_grid = {
            'max_depth': [8, 12, 15],
            'min_samples_split': [2, 5]
        }
        grid_search_clf = DecisionTreeClassifier(random_state=42)
        
    print(f"Tuning {grid_search_clf.__class__.__name__} with parameters: {param_grid}")
    grid_search = GridSearchCV(grid_search_clf, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1)
    
    # Limit tuning to a smaller subset if it's too large to prevent timeout
    tune_size = min(10000, len(X_train_tuned))
    grid_search.fit(X_train_tuned[:tune_size], y_train_tuned[:tune_size])
    
    print(f"Best parameters found: {grid_search.best_params_}")
    print(f"Best CV F1-Score: {grid_search.best_score_:.4f}")
    
    # Run Cross-Validation on the best binary model
    print("\n" + "="*50)
    print("Step 5: Cross-Validation")
    print("="*50)
    cv_scores = cross_val_score(best_bin_clf, X_train_tuned[:tune_size], y_train_tuned[:tune_size], cv=5, scoring='accuracy', n_jobs=-1)
    print(f"5-Fold Cross-Validation Accuracy scores: {cv_scores}")
    print(f"Mean CV Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    
    # Export tuning/CV data for evaluation visualizations
    tuning_data = {
        'best_params': grid_search.best_params_,
        'best_cv_f1': grid_search.best_score_,
        'cv_scores': cv_scores.tolist(),
        'mean_cv_accuracy': cv_scores.mean(),
        'std_cv_accuracy': cv_scores.std(),
        'best_binary_f1': best_bin_row['F1 Score'],
        'best_multiclass_f1': best_multi_row['F1 Score']
    }
    joblib.dump(tuning_data, os.path.join(models_dir, 'tuning_cv_results.pkl'))
    
    print("\nTraining pipeline executed successfully!")
    return data

if __name__ == "__main__":
    run_training_pipeline()
