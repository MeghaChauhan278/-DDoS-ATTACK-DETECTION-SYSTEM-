import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg') # Set non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve, 
    average_precision_score, classification_report
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import learning_curve

def generate_visualizations(models_dir='models', static_dir='static/images'):
    """Generates all B.Tech level model evaluation plots and saves them as images."""
    os.makedirs(static_dir, exist_ok=True)
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        'figure.facecolor': '#111827', # Dark slate gray
        'axes.facecolor': '#1f2937',   # Charcoal
        'text.color': '#f9fafb',       # Light off-white
        'axes.labelcolor': '#e5e7eb',
        'xtick.color': '#9ca3af',
        'ytick.color': '#9ca3af',
        'grid.color': '#374151'
    })
    
    # 1. Load models and configurations
    try:
        best_config = joblib.load(os.path.join(models_dir, 'best_config_metadata.pkl'))
        best_bin_clf = joblib.load(os.path.join(models_dir, 'best_binary_model.pkl'))
        best_multi_clf = joblib.load(os.path.join(models_dir, 'best_multiclass_model.pkl'))
        scaler_full = joblib.load(os.path.join(models_dir, 'scaler_full.pkl'))
        scaler_selected = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        label_encoder = joblib.load(os.path.join(models_dir, 'label_encoder.pkl'))
        df_compare = joblib.load(os.path.join(models_dir, 'comparison_results.pkl'))
    except Exception as e:
        print(f"Error loading models or results: {e}")
        print("Make sure you run train_model.py first before running evaluation.")
        return
        
    print("Generating evaluation graphs...")
    
    # We need a small validation dataset to run the calculations on
    # To keep this script fast and independent, we'll reload a test sample from preprocessing
    import preprocessing
    data = preprocessing.prepare_and_save_data(sample_limit=10000)
    
    # Determine which features were used for best models
    bin_feat_type = best_config['binary']['feature_type']
    X_test_bin = data['X_test_sel'] if bin_feat_type == 'Top Features' else data['X_test_full']
    y_test_bin = data['y_test_bin']
    
    multi_feat_type = best_config['multiclass']['feature_type']
    X_test_multi = data['X_test_sel'] if multi_feat_type == 'Top Features' else data['X_test_full']
    y_test_multi = data['y_test_multi']
    
    # Pre-calculate predictions
    y_pred_bin = best_bin_clf.predict(X_test_bin)
    y_pred_multi = best_multi_clf.predict(X_test_multi)
    
    # Check probabilities
    y_proba_bin = None
    if hasattr(best_bin_clf, "predict_proba"):
        y_proba_bin = best_bin_clf.predict_proba(X_test_bin)[:, 1]
    elif hasattr(best_bin_clf, "decision_function"):
        y_proba_bin = best_bin_clf.decision_function(X_test_bin)
        
    y_proba_multi = None
    if hasattr(best_multi_clf, "predict_proba"):
        y_proba_multi = best_multi_clf.predict_proba(X_test_multi)
    
    # ----------------------------------------------------
    # Plot 1: Binary Classification Confusion Matrix
    # ----------------------------------------------------
    plt.figure(figsize=(6, 5))
    cm_bin = confusion_matrix(y_test_bin, y_pred_bin)
    sns.heatmap(cm_bin, annot=True, fmt='d', cmap='Purples', 
                xticklabels=['Benign', 'DDoS'], yticklabels=['Benign', 'DDoS'],
                cbar=False, annot_kws={"size": 14})
    plt.title('Binary Classification Confusion Matrix', fontsize=14, pad=15)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(static_dir, 'confusion_matrix_binary.png'), dpi=150, facecolor='#111827')
    plt.close()
    
    # ----------------------------------------------------
    # Plot 2: Multi-class Confusion Matrix
    # ----------------------------------------------------
    plt.figure(figsize=(8, 7))
    cm_multi = confusion_matrix(y_test_multi, y_pred_multi)
    labels_list = label_encoder.classes_
    sns.heatmap(cm_multi, annot=True, fmt='d', cmap='Purples',
                xticklabels=labels_list, yticklabels=labels_list,
                cbar=False, annot_kws={"size": 11})
    plt.title('Multi-class Attack Confusion Matrix', fontsize=14, pad=15)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(static_dir, 'confusion_matrix_multiclass.png'), dpi=150, facecolor='#111827')
    plt.close()
    
    # ----------------------------------------------------
    # Plot 3: Binary ROC & PR Curves
    # ----------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # ROC Curve
    if y_proba_bin is not None:
        fpr, tpr, _ = roc_curve(y_test_bin, y_proba_bin)
        roc_auc = auc(fpr, tpr)
        ax1.plot(fpr, tpr, color='#a855f7', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        ax1.plot([0, 1], [0, 1], color='#ef4444', lw=1, linestyle='--')
        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('Binary ROC Curve')
        ax1.legend(loc="lower right")
        
        # PR Curve
        precision, recall, _ = precision_recall_curve(y_test_bin, y_proba_bin)
        ap_score = average_precision_score(y_test_bin, y_proba_bin)
        ax2.plot(recall, precision, color='#3b82f6', lw=2, label=f'PR curve (AP = {ap_score:.4f})')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Binary Precision-Recall Curve')
        ax2.legend(loc="lower left")
        
    plt.tight_layout()
    plt.savefig(os.path.join(static_dir, 'roc_pr_binary.png'), dpi=150, facecolor='#111827')
    plt.close()
    
    # ----------------------------------------------------
    # Plot 4: Permutation Feature Importance for Explainability (XAI)
    # ----------------------------------------------------
    print("Calculating permutation feature importance (Explainable AI)...")
    plt.figure(figsize=(10, 6))
    
    # Let's perform permutation importance on selected features binary model for cleaner presentation
    result = permutation_importance(
        best_bin_clf, X_test_bin, y_test_bin, n_repeats=5, random_state=42, n_jobs=-1
    )
    
    sorted_importances_idx = result.importances_mean.argsort()[::-1]
    feature_names = data['selected_features'] if bin_feat_type == 'Top Features' else data['all_features']
    
    # Take top 12 features for display
    top_indices = sorted_importances_idx[:12]
    top_names = [feature_names[i] for i in top_indices]
    top_means = result.importances_mean[top_indices]
    
    df_importances = pd.DataFrame({
        'Feature': top_names,
        'Importance': top_means
    }).sort_values(by='Importance', ascending=True)
    
    sns.barplot(data=df_importances, x='Importance', y='Feature', palette='magma')
    plt.title('Permutation Feature Importance (XAI)', fontsize=14, pad=15)
    plt.xlabel('Decrease in Accuracy Score', fontsize=12)
    plt.ylabel('Network Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(static_dir, 'feature_importance.png'), dpi=150, facecolor='#111827')
    plt.close()
    
    # ----------------------------------------------------
    # Plot 5: Model Comparison Bar Charts
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='#111827')
    ax.set_facecolor('#1f2937')
    
    # Focus comparison on F1-Score across different settings
    sns.barplot(
        data=df_compare, 
        x='Model Name', 
        y='F1 Score', 
        hue='Feature Type', 
        palette='viridis',
        ax=ax
    )
    
    # Title and labels with high contrast
    ax.set_title('Model Performance Comparison (F1-Score)', fontsize=14, color='#f9fafb', pad=15, fontweight='bold')
    ax.set_xlabel('Machine Learning Model', fontsize=12, color='#e5e7eb', labelpad=10)
    ax.set_ylabel('F1 Score', fontsize=12, color='#e5e7eb', labelpad=10)
    
    # Configure tick styles and spacing
    ax.tick_params(axis='x', colors='#9ca3af', labelsize=10)
    ax.tick_params(axis='y', colors='#9ca3af', labelsize=10)
    plt.xticks(rotation=25, ha='right')
    
    # Grid formatting
    ax.grid(True, color='#374151', linestyle=':', alpha=0.6)
    
    # Legend custom styling
    legend = ax.legend(loc='lower left', facecolor='#1f2937', edgecolor='#374151')
    plt.setp(legend.get_texts(), color='#f9fafb')
    
    ax.set_ylim([0.0, 1.05])
    plt.tight_layout()
    plt.savefig(os.path.join(static_dir, 'model_comparison.png'), dpi=150, facecolor='#111827', edgecolor='none')
    plt.close()
    
    # ----------------------------------------------------
    # Plot 6: Learning Curve (for the best binary model)
    # ----------------------------------------------------
    print("Generating learning curve...")
    plt.figure(figsize=(8, 5))
    
    # Limit sizes to train on
    train_sizes, train_scores, test_scores = learning_curve(
        best_bin_clf, X_test_bin, y_test_bin, cv=3, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5), scoring='accuracy'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    plt.plot(train_sizes, train_mean, 'o-', color='#3b82f6', label='Training score')
    plt.plot(train_sizes, test_mean, 'o-', color='#10b981', label='Cross-validation score')
    
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color='#3b82f6')
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.15, color='#10b981')
    
    plt.title('Learning Curve (Best Binary Model)', fontsize=14, pad=15)
    plt.xlabel('Training Examples')
    plt.ylabel('Accuracy')
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(static_dir, 'learning_curve.png'), dpi=150, facecolor='#111827')
    plt.close()
    
    # Generate classification reports as simple text files for Flask rendering
    with open(os.path.join(models_dir, 'binary_classification_report.txt'), 'w') as f:
        f.write(classification_report(y_test_bin, y_pred_bin, target_names=['Benign', 'DDoS']))
        
    with open(os.path.join(models_dir, 'multiclass_classification_report.txt'), 'w') as f:
        f.write(classification_report(y_test_multi, y_pred_multi, target_names=labels_list))
        
    print("All evaluation plots generated and saved successfully!")

if __name__ == "__main__":
    generate_visualizations()
