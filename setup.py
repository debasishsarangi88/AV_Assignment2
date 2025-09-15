#!/usr/bin/env python3
"""
Setup script for Healthcare ML Analysis project.

This script helps set up the environment and run the analysis.
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages."""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing requirements: {e}")
        return False

def check_data_file():
    """Check if data file exists."""
    if os.path.exists("healthcare_data.csv"):
        print("✓ Data file found!")
        return True
    else:
        print("✗ Data file not found. Please ensure healthcare_data.csv is in the current directory.")
        return False

def run_analysis():
    """Run the data analysis."""
    print("Running data analysis...")
    try:
        subprocess.check_call([sys.executable, "data_analysis.py"])
        print("✓ Data analysis completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error running analysis: {e}")
        return False

def run_model_training():
    """Run the model training."""
    print("Running model training...")
    try:
        subprocess.check_call([sys.executable, "model_training.py"])
        print("✓ Model training completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error running model training: {e}")
        return False

def main():
    """Main setup function."""
    print("Healthcare ML Analysis Setup")
    print("=" * 40)
    
    # Check data file
    if not check_data_file():
        return False
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Ask user what to run
    print("\nWhat would you like to run?")
    print("1. Data Analysis only")
    print("2. Model Training only")
    print("3. Both Analysis and Model Training")
    print("4. Just setup (install requirements)")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == "1":
        run_analysis()
    elif choice == "2":
        run_model_training()
    elif choice == "3":
        run_analysis()
        run_model_training()
    elif choice == "4":
        print("Setup complete! You can now run the Jupyter notebook or individual scripts.")
    else:
        print("Invalid choice. Please run the script again.")
        return False
    
    print("\nSetup complete!")
    print("\nTo run the full analysis in Jupyter notebook:")
    print("jupyter notebook healthcare_ml_analysis.ipynb")
    
    return True

if __name__ == "__main__":
    main()
