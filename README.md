# Healthcare Data Machine Learning Analysis

## Project Overview

This project analyzes healthcare data to predict health outcomes using various machine learning algorithms. The dataset contains patient information including demographics, lifestyle factors, and health metrics for 10,000 patients.

## Dataset Information

- **Source**: Healthcare Data Preprocessed CSV from [S3 URL](https://s3.amazonaws.com/thinkific-import/118220/aJ17yZkR3SQbeSq7Aobq_Healthcare_Data_Preprocessed.csv)
- **Records**: 10,000 patients
- **Features**: 23 attributes including:
  - Demographics: Age, BMI, Blood Group
  - Health Metrics: Blood Pressure, Cholesterol, Glucose Level, Heart Rate
  - Lifestyle Factors: Sleep Hours, Exercise Hours, Water Intake, Stress Level
  - Behavioral Factors: Smoking, Alcohol, Diet, Mental Health, Physical Activity
  - Medical History: Medical History, Allergies
- **Target**: Binary classification (0/1) for health outcome prediction

## Project Structure

```
Anova_healthcare/
├── healthcare_data.csv              # Original dataset
├── healthcare_ml_analysis.ipynb    # Main Jupyter notebook
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
└── Building_your_first_ML_Model.pdf # Project instructions
```

## Features

### 1. Exploratory Data Analysis (EDA)
- Dataset overview and basic statistics
- Missing value analysis
- Target variable distribution
- Numerical features distribution
- Correlation matrix analysis
- Categorical features analysis

### 2. Data Preprocessing
- Data type conversion
- Missing value handling
- Boolean column processing

### 3. Feature Engineering
- BMI categorization (Underweight, Normal, Overweight, Obese)
- Age grouping (Young, Middle-aged, Senior, Elderly)
- Blood pressure categorization (Low, Normal, High, Very High)
- One-hot encoding for categorical features

### 4. Machine Learning Models
- **Logistic Regression**: Linear baseline model
- **Random Forest**: Ensemble tree-based model
- **Gradient Boosting**: Boosting ensemble model
- **Support Vector Machine (SVM)**: Kernel-based model
- **XGBoost**: Advanced gradient boosting
- **LightGBM**: Light gradient boosting machine

### 5. Model Evaluation
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC analysis
- Confusion matrix visualization
- Cross-validation analysis
- Feature importance analysis

### 6. Visualizations
- Distribution plots for all features
- Correlation heatmaps
- Model performance comparisons
- ROC curves
- Feature importance charts

## Installation and Setup

### Option 1: Using UV (Recommended - Fastest)

1. **Install UV** (if not already installed)
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Navigate to project directory**
   ```bash
   cd /path/to/Anova_healthcare
   ```

3. **Run the analysis with UV**
   ```bash
   # Quick data analysis
   uv run python data_analysis.py
   
   # Full model training
   uv run python model_training.py
   
   # Jupyter notebook
   uv run jupyter notebook healthcare_ml_analysis.ipynb
   ```

### Option 2: Using pip

1. **Clone or download the project**
   ```bash
   cd /path/to/Anova_healthcare
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the analysis**
   ```bash
   jupyter notebook healthcare_ml_analysis.ipynb
   ```

### Option 3: Using setup scripts

```bash
# Traditional setup
python setup.py

# UV-based setup (recommended)
python setup_uv.py
```

## Dependencies

- pandas==2.0.3
- numpy==1.24.3
- matplotlib==3.7.2
- seaborn==0.12.2
- scikit-learn==1.3.0
- jupyter==1.0.0
- plotly==5.15.0
- xgboost==1.7.6
- lightgbm==4.0.0
- imbalanced-learn==0.11.0

## Usage

### Using UV (Recommended)

1. **Quick data analysis**
   ```bash
   uv run python data_analysis.py
   ```

2. **Full model training and evaluation**
   ```bash
   uv run python model_training.py
   ```

3. **Interactive Jupyter notebook**
   ```bash
   uv run jupyter notebook healthcare_ml_analysis.ipynb
   ```

### Using Traditional pip

1. **Activate virtual environment**
   ```bash
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. **Open the Jupyter notebook**
   ```bash
   jupyter notebook healthcare_ml_analysis.ipynb
   ```

3. **Run all cells** to execute the complete analysis

4. **View results** in the notebook output

## Key Findings

The analysis provides insights into:
- Which health factors are most predictive of health outcomes
- Model performance comparison across different algorithms
- Feature importance rankings
- Data quality and distribution patterns

## Model Performance

The project compares 6 different machine learning algorithms:
- Logistic Regression
- Random Forest
- Gradient Boosting
- SVM
- XGBoost
- LightGBM

Each model is evaluated using multiple metrics to ensure comprehensive performance assessment.

## Future Enhancements

1. **Hyperparameter Tuning**: Implement grid search for optimal parameters
2. **Feature Selection**: Advanced feature selection techniques
3. **Ensemble Methods**: Combine multiple models for better performance
4. **Deep Learning**: Neural network implementations
5. **Real-time Prediction**: API development for production use

