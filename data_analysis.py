#!/usr/bin/env python3
"""
Healthcare Data Analysis Script

This script provides additional analysis functions for the healthcare dataset.
It can be run independently or imported into the Jupyter notebook.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def load_and_explore_data(filepath='healthcare_data.csv'):
    """
    Load the healthcare dataset and perform initial exploration.
    
    Args:
        filepath (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    print("Loading healthcare dataset...")
    df = pd.read_csv(filepath)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    
    return df

def analyze_target_distribution(df, target_col='Target'):
    """
    Analyze the distribution of the target variable.
    
    Args:
        df (pd.DataFrame): Dataset
        target_col (str): Name of target column
    """
    print(f"\nTarget Variable Analysis:")
    print(f"Distribution: {df[target_col].value_counts().to_dict()}")
    print(f"Balance ratio: {df[target_col].value_counts()[0] / df[target_col].value_counts()[1]:.2f}")
    
    # Plot distribution
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    df[target_col].value_counts().plot(kind='bar')
    plt.title('Target Distribution')
    plt.xlabel('Target Class')
    plt.ylabel('Count')
    
    plt.subplot(1, 2, 2)
    df[target_col].value_counts().plot(kind='pie', autopct='%1.1f%%')
    plt.title('Target Distribution (%)')
    
    plt.tight_layout()
    plt.show()

def analyze_numerical_features(df, numerical_cols=None):
    """
    Analyze numerical features in the dataset.
    
    Args:
        df (pd.DataFrame): Dataset
        numerical_cols (list): List of numerical column names
    """
    if numerical_cols is None:
        numerical_cols = ['Age', 'BMI', 'Blood_Pressure', 'Cholesterol', 'Glucose_Level', 
                         'Heart_Rate', 'Sleep_Hours', 'Exercise_Hours', 'Water_Intake', 'Stress_Level']
    
    print(f"\nNumerical Features Analysis:")
    print(df[numerical_cols].describe())
    
    # Plot distributions
    fig, axes = plt.subplots(2, 5, figsize=(20, 10))
    axes = axes.ravel()
    
    for i, col in enumerate(numerical_cols):
        axes[i].hist(df[col], bins=30, alpha=0.7, edgecolor='black')
        axes[i].set_title(f'{col} Distribution')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.show()

def analyze_correlations(df, numerical_cols=None, target_col='Target'):
    """
    Analyze correlations between features and target.
    
    Args:
        df (pd.DataFrame): Dataset
        numerical_cols (list): List of numerical column names
        target_col (str): Name of target column
    """
    if numerical_cols is None:
        numerical_cols = ['Age', 'BMI', 'Blood_Pressure', 'Cholesterol', 'Glucose_Level', 
                         'Heart_Rate', 'Sleep_Hours', 'Exercise_Hours', 'Water_Intake', 'Stress_Level']
    
    # Correlation with target
    correlations = df[numerical_cols + [target_col]].corr()[target_col].drop(target_col)
    correlations = correlations.sort_values(key=abs, ascending=False)
    
    print(f"\nFeature Correlations with Target:")
    print(correlations)
    
    # Plot correlation heatmap
    plt.figure(figsize=(12, 10))
    correlation_matrix = df[numerical_cols + [target_col]].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f')
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.show()

def quick_model_analysis(df, target_col='Target'):
    """
    Perform a quick model analysis using Random Forest.
    
    Args:
        df (pd.DataFrame): Dataset
        target_col (str): Name of target column
    """
    print(f"\nQuick Model Analysis:")
    
    # Prepare data
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Print results
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10))
    
    return model, X_test, y_test, y_pred

def main():
    """
    Main function to run the analysis.
    """
    print("Healthcare Data Analysis")
    print("=" * 50)
    
    # Load data
    df = load_and_explore_data()
    
    # Analyze target
    analyze_target_distribution(df)
    
    # Analyze numerical features
    analyze_numerical_features(df)
    
    # Analyze correlations
    analyze_correlations(df)
    
    # Quick model analysis
    model, X_test, y_test, y_pred = quick_model_analysis(df)
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
