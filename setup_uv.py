#!/usr/bin/env python3
"""
UV-based setup script for Healthcare ML Analysis project.

This script uses UV for fast package management and environment setup.
"""

import subprocess
import sys
import os

def check_uv_installed():
    """Check if UV is installed."""
    try:
        result = subprocess.run(["uv", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✓ UV is installed: {result.stdout.strip()}")
            return True
        else:
            print("✗ UV is not installed or not in PATH")
            return False
    except FileNotFoundError:
        print("✗ UV is not installed or not in PATH")
        return False

def install_uv():
    """Install UV if not present."""
    print("Installing UV...")
    try:
        subprocess.check_call(["curl", "-LsSf", "https://astral.sh/uv/install.sh", "|", "sh"], shell=True)
        print("✓ UV installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing UV: {e}")
        return False

def setup_environment():
    """Set up the virtual environment using UV."""
    print("Setting up virtual environment with UV...")
    try:
        # Create virtual environment
        subprocess.check_call(["uv", "venv"])
        print("✓ Virtual environment created!")
        
        # Install dependencies
        subprocess.check_call(["uv", "pip", "install", "-r", "requirements.txt"])
        print("✓ Dependencies installed!")
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error setting up environment: {e}")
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
    """Run the data analysis using UV."""
    print("Running data analysis with UV...")
    try:
        subprocess.check_call(["uv", "run", "python", "data_analysis.py"])
        print("✓ Data analysis completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error running analysis: {e}")
        return False

def run_model_training():
    """Run the model training using UV."""
    print("Running model training with UV...")
    try:
        subprocess.check_call(["uv", "run", "python", "model_training.py"])
        print("✓ Model training completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error running model training: {e}")
        return False

def run_jupyter():
    """Run Jupyter notebook using UV."""
    print("Starting Jupyter notebook with UV...")
    try:
        subprocess.check_call(["uv", "run", "jupyter", "notebook", "healthcare_ml_analysis.ipynb"])
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error running Jupyter: {e}")
        return False

def main():
    """Main setup function using UV."""
    print("Healthcare ML Analysis Setup with UV")
    print("=" * 45)
    
    # Check if UV is installed
    if not check_uv_installed():
        if not install_uv():
            print("Please install UV manually: curl -LsSf https://astral.sh/uv/install.sh | sh")
            return False
    
    # Check data file
    if not check_data_file():
        return False
    
    # Setup environment
    if not setup_environment():
        return False
    
    # Ask user what to run
    print("\nWhat would you like to run?")
    print("1. Data Analysis only")
    print("2. Model Training only")
    print("3. Both Analysis and Model Training")
    print("4. Start Jupyter Notebook")
    print("5. Just setup (install dependencies)")
    
    choice = input("\nEnter your choice (1-5): ").strip()
    
    if choice == "1":
        run_analysis()
    elif choice == "2":
        run_model_training()
    elif choice == "3":
        run_analysis()
        run_model_training()
    elif choice == "4":
        run_jupyter()
    elif choice == "5":
        print("Setup complete! You can now run the analysis.")
    else:
        print("Invalid choice. Please run the script again.")
        return False
    
    print("\nSetup complete!")
    print("\nTo run the full analysis in Jupyter notebook:")
    print("uv run jupyter notebook healthcare_ml_analysis.ipynb")
    print("\nTo run individual scripts:")
    print("uv run python data_analysis.py")
    print("uv run python model_training.py")
    
    return True

if __name__ == "__main__":
    main()
