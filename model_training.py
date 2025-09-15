#!/usr/bin/env python3
"""
Healthcare Model Training Script

This script trains and evaluates multiple machine learning models
on the healthcare dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

def prepare_data(df, target_col='Target'):
    """
    Prepare data for machine learning.
    
    Args:
        df (pd.DataFrame): Dataset
        target_col (str): Name of target column
        
    Returns:
        tuple: X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled
    """
    # Prepare features and target
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Class distribution in training set: {y_train.value_counts().to_dict()}")
    print(f"Class distribution in test set: {y_test.value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled

def train_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled):
    """
    Train multiple machine learning models.
    
    Args:
        X_train, X_test: Training and test features
        y_train, y_test: Training and test targets
        X_train_scaled, X_test_scaled: Scaled features
        
    Returns:
        dict: Results dictionary with model performance
    """
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'SVM': SVC(random_state=42, probability=True),
        'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
        'LightGBM': lgb.LGBMClassifier(random_state=42, verbose=-1)
    }
    
    # Train and evaluate models
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Use scaled data for models that need it
        if name in ['Logistic Regression', 'SVM']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results[name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'model': model,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"{name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")
    
    return results

def plot_model_comparison(results):
    """
    Plot model performance comparison.
    
    Args:
        results (dict): Results dictionary from train_models
    """
    # Create results dataframe
    results_df = pd.DataFrame({k: {m: v for m, v in results[k].items() if m != 'model' and m != 'predictions' and m != 'probabilities'} 
                              for k in results}).T
    
    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Accuracy comparison
    axes[0, 0].bar(results_df.index, results_df['accuracy'])
    axes[0, 0].set_title('Model Accuracy Comparison')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # F1 Score comparison
    axes[0, 1].bar(results_df.index, results_df['f1_score'])
    axes[0, 1].set_title('Model F1 Score Comparison')
    axes[0, 1].set_ylabel('F1 Score')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # AUC comparison
    axes[1, 0].bar(results_df.index, results_df['auc'])
    axes[1, 0].set_title('Model AUC Comparison')
    axes[1, 0].set_ylabel('AUC')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Precision vs Recall
    axes[1, 1].scatter(results_df['precision'], results_df['recall'], s=100)
    for i, model in enumerate(results_df.index):
        axes[1, 1].annotate(model, (results_df['precision'][i], results_df['recall'][i]), 
                           xytext=(5, 5), textcoords='offset points')
    axes[1, 1].set_xlabel('Precision')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].set_title('Precision vs Recall')
    
    plt.tight_layout()
    plt.show()
    
    return results_df

def analyze_best_model(results, X_test, y_test):
    """
    Analyze the best performing model.
    
    Args:
        results (dict): Results dictionary from train_models
        X_test: Test features
        y_test: Test targets
    """
    # Find best model
    results_df = pd.DataFrame({k: {m: v for m, v in results[k].items() if m != 'model' and m != 'predictions' and m != 'probabilities'} 
                              for k in results}).T
    best_model_name = results_df['f1_score'].idxmax()
    best_model = results[best_model_name]['model']
    best_predictions = results[best_model_name]['predictions']
    best_probabilities = results[best_model_name]['probabilities']
    
    print(f"\nBest Model: {best_model_name}")
    print(f"Performance: {results_df.loc[best_model_name]}")
    
    # Confusion Matrix and ROC Curve
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_test, best_predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    plt.subplot(1, 2, 2)
    fpr, tpr, _ = roc_curve(y_test, best_probabilities)
    auc_score = roc_auc_score(y_test, best_probabilities)
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {best_model_name}')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Feature importance
    if hasattr(best_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': X_test.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(data=feature_importance.head(15), x='importance', y='feature')
        plt.title(f'Top 15 Feature Importances - {best_model_name}')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.show()
        
        print("\nTop 10 Most Important Features:")
        print(feature_importance.head(10))
    
    return best_model_name, best_model

def main():
    """
    Main function to run model training and evaluation.
    """
    print("Healthcare Model Training")
    print("=" * 50)
    
    # Load data
    df = pd.read_csv('healthcare_data.csv')
    print(f"Dataset loaded: {df.shape}")
    
    # Prepare data
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = prepare_data(df)
    
    # Train models
    results = train_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled)
    
    # Plot comparison
    results_df = plot_model_comparison(results)
    
    # Analyze best model
    best_model_name, best_model = analyze_best_model(results, X_test, y_test)
    
    print(f"\nModel training complete!")
    print(f"Best model: {best_model_name}")
    
    return results, results_df, best_model_name, best_model

if __name__ == "__main__":
    results, results_df, best_model_name, best_model = main()
