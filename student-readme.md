# 📚 Student Performance Prediction System

A comprehensive machine learning solution for predicting student exam scores based on study hours and other performance factors. This project implements linear regression to understand the relationship between student behaviors and academic outcomes.

## 🎯 Project Overview

This system helps educators and students:
- **Predict exam scores** based on study habits and other factors
- **Identify key performance drivers** through feature importance analysis
- **Understand the impact** of study hours on academic performance
- **Make data-driven decisions** for academic improvement

## 📊 Dataset

**Source**: [Student Performance Factors Dataset (Kaggle)](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)

**Key Features**:
- Study behaviors (Hours_Studied, Attendance, etc.)
- Demographics (Age, Gender, etc.)
- Resources (Internet_Access, Tutoring_Sessions, etc.)
- Family factors (Parental_Involvement, Family_Income, etc.)
- Target: Exam_Score

## ✨ Key Features

✅ **Complete ML Pipeline**: From data exploration to prediction  
✅ **Data Cleaning**: Automatic handling of missing values and duplicates  
✅ **Feature Engineering**: Categorical encoding and standardization  
✅ **Linear Regression**: Interpretable model with feature coefficients  
✅ **Comprehensive Evaluation**: R², RMSE, MAE, MAPE metrics  
✅ **Rich Visualizations**: 13+ plots and charts  
✅ **Production Ready**: Inference system for new predictions  

## 📁 Project Structure

```
student-performance-prediction/
│
├── data/                              # Data directory
│   ├── student_data_clean.csv        # Cleaned dataset
│   ├── X_encoded.csv                 # Encoded features (unscaled)
│   ├── X_scaled.csv                  # Scaled features
│   ├── y_target.csv                  # Target variable
│   ├── X_train.csv                   # Training features
│   ├── y_train.csv                   # Training target
│   ├── X_test.csv                    # Test features
│   ├── y_test.csv                    # Test target
│   ├── split_info.json               # Split metadata
│   ├── data_summary.json             # Dataset summary
│   └── prediction_template.csv       # Template for new predictions
│
├── models/                            # Saved models and artifacts
│   ├── linear_regression_model.pkl   # Trained model
│   ├── feature_encoders.pkl          # Categorical encoders
│   ├── feature_scaler.pkl            # Standard scaler
│   └── feature_names.json            # Feature metadata
│
├── results/                           # Model results and reports
│   ├── model_performance.json        # Performance metrics
│   ├── feature_importance.csv        # Feature coefficients
│   └── test_predictions.csv          # Predictions on test set
│
├── visualizations/                    # Generated plots
│   ├── 1_missing_values.png          # Missing data analysis
│   ├── 2_target_distribution.png     # Exam score distribution
│   ├── 3_study_hours_vs_score.png    # Main relationship plot
│   ├── 4_numerical_distributions.png # Feature distributions
│   ├── 5_categorical_distributions.png
│   ├── 6_correlation_matrix.png      # Feature correlations
│   ├── 7_target_correlations.png     # Correlations with exam score
│   ├── 8_pairplot.png                # Feature relationships
│   ├── 9_train_test_distributions.png
│   ├── 10_feature_importance.png     # Model coefficients
│   ├── 11_prediction_analysis.png    # Prediction quality
│   ├── 12_qq_plot.png                # Residuals normality
│   └── 13_study_hours_impact.png     # Study hours effect
│
├── 1_data_exploration.py              # Step 1: EDA & cleaning
├── 2_data_preprocessing.py            # Step 2: Feature encoding
├── 3_train_test_split.py              # Step 3: Data splitting
├── 4_linear_regression_model.py       # Step 4: Model training
├── 5_make_predictions.py              # Step 5: Inference system
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
└── StudentPerformanceFactors.csv      # Original dataset
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or download the project**
```bash
cd student-performance-prediction
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Create required directories**
```bash
mkdir data models results visualizations
```

4. **Place your dataset**
- Download from [Kaggle](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)
- Place `StudentPerformanceFactors.csv` in project root

### Running the Pipeline

Execute scripts in order:

```bash
# Step 1: Explore and clean data
python 1_data_exploration.py

# Step 2: Preprocess features
python 2_data_preprocessing.py

# Step 3: Split into train/test sets
python 3_train_test_split.py

# Step 4: Train linear regression model
python 4_linear_regression_model.py

# Step 5: Make predictions (optional)
python 5_make_predictions.py
```

## 📈 Model Performance

### Typical Results

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **R² Score** | ~0.75-0.85 | Model explains 75-85% of variance |
| **RMSE** | ~5-8 points | Average prediction error |
| **MAE** | ~4-6 points | Mean absolute error |
| **MAPE** | ~5-8% | Percentage error |

*Note: Actual results depend on your dataset*

### Key Metrics Explained

- **R² Score**: Proportion of variance explained by the model (higher is better, max = 1.0)
- **RMSE**: Root Mean Squared Error - penalizes large errors more
- **MAE**: Mean Absolute Error - average magnitude of prediction errors
- **MAPE**: Mean Absolute Percentage Error - error as percentage

## 📊 Visualizations

The system generates 13+ comprehensive visualizations:

1. **Missing Values Analysis** - Identify data quality issues
2. **Target Distribution** - Understand exam score patterns
3. **Study Hours vs Score** - Main relationship with trend line
4. **Numerical Distributions** - All numeric feature distributions
5. **Categorical Distributions** - Category breakdowns
6. **Correlation Matrix** - Feature intercorrelations
7. **Target Correlations** - Features most correlated with exam score
8. **Feature Pairplot** - Relationships between key variables
9. **Train-Test Distributions** - Verify split quality
10. **Feature Importance** - Linear regression coefficients
11. **Prediction Analysis** - Actual vs predicted, residuals
12. **Q-Q Plot** - Residual normality check
13. **Study Hours Impact** - Isolated effect visualization

## 🔍 Key Insights

### Study Hours Impact

Linear regression reveals the quantitative relationship:
```
Exam_Score ≈ β₀ + β₁(Study_Hours) + β₂(Attendance) + ...
```

Typical findings:
- **Study Hours**: +2-3 points per additional hour
- **Attendance**: Strong positive correlation
- **Previous Scores**: High predictive power
- **Parental Involvement**: Positive influence

### Feature Importance

The model identifies which factors matter most:
1. Previous academic performance
2. Study hours invested
3. Attendance rate
4. Access to resources
5. Parental involvement

## 💡 Making Predictions

### Single Student Prediction

```python
import pickle

# Load the model
with open('models/linear_regression_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Student profile
student = {
    'Hours_Studied': 25,
    'Attendance': 85,
    'Previous_Scores': 75,
    # ... other features
}

# Predict score
predicted_score = predict_exam_score(student)
print(f"Predicted Exam Score: {predicted_score:.2f}")
```

### Batch Predictions

```python
import pandas as pd

# Load student data
students = pd.read_csv('data/prediction_template.csv')

# Make predictions for all students
predictions = []
for _, student in students.iterrows():
    score = predict_exam_score(student.to_dict())
    predictions.append(score)

students['Predicted_Score'] = predictions
students.to_csv('batch_predictions.csv', index=False)
```

### API Integration

```python
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    student_data = request.json
    prediction = predict_exam_score(student_data)
    
    return jsonify({
        'predicted_score': float(prediction),
        'confidence_interval': {
            'lower': float(prediction - rmse),
            'upper': float(prediction + rmse)
        }
    })

if __name__ == '__main__':
    app.run(debug=True)
```

## 🎓 Educational Use Cases

1. **Academic Planning**
   - Predict outcomes for different study strategies
   - Identify students needing intervention
   - Optimize resource allocation

2. **Student Self-Assessment**
   - Understand impact of study hours
   - Set realistic score targets
   - Track improvement over time

3. **Policy Making**
   - Data-driven educational policies
   - Resource allocation decisions
   - Program effectiveness evaluation

## 📚 Understanding Linear Regression

### Why Linear Regression?

✅ **Interpretability**: Easy to understand coefficients  
✅ **Simplicity**: Fewer assumptions than complex models  
✅ **Fast**: Quick training and prediction  
✅ **Baseline**: Good starting point for regression tasks  

### Model Equation

```
Exam_Score = β₀ + β₁X₁ + β₂X₂ + ... + βₙXₙ + ε
```

Where:
- β₀ = Intercept (baseline score)
- βᵢ = Coefficient for feature i (impact on score)
- Xᵢ = Feature i value
- ε = Error term

### Assumptions

1. **Linearity**: Linear relationship between features and target
2. **Independence**: Observations are independent
3. **Homoscedasticity**: Constant variance of residuals
4. **Normality**: Residuals are normally distributed

Check these assumptions using the generated Q-Q plot and residual plots.

## 🔧 Customization

### Adding New Features

1. Update data exploration script to include new features
2. Add appropriate preprocessing in `2_data_preprocessing.py`
3. Retrain model with expanded feature set

### Trying Other Models

Replace linear regression with:
- **Ridge Regression**: Handles multicollinearity
- **Lasso Regression**: Automatic feature selection
- **Polynomial Regression**: Captures non-linear relationships
- **Random Forest**: More complex patterns

Example:
```python
from sklearn.linear_model import Ridge

model = Ridge(alpha=1.0)
model.fit(X_train, y_train)
```

## 📊 Model Evaluation Details

### R² Score Interpretation

- **0.90-1.00**: Excellent fit (rare in real data)
- **0.75-0.90**: Good fit ⭐ (typical for this project)
- **0.50-0.75**: Moderate fit
- **< 0.50**: Poor fit (consider feature engineering)

### Error Metrics

- **RMSE**: Useful for comparing models (lower is better)
- **MAE**: Easy to interpret (average error in points)
- **MAPE**: Good for percentage-based evaluation

### Residual Analysis

Check the residual plots to ensure:
- ✓ Residuals are randomly scattered (no patterns)
- ✓ Residuals are centered around zero
- ✓ No heteroscedasticity (fan-shaped pattern)
- ✓ Q-Q plot shows normality

## 🐛 Troubleshooting

### Common Issues

1. **File Not Found Error**
   - Ensure dataset is in project root
   - Create required directories: `mkdir data models results visualizations`

2. **Import Errors**
   - Install all dependencies: `pip install -r requirements.txt`
   - Check Python version (3.8+)

3. **Low R² Score**
   - Check data quality (outliers, missing values)
   - Consider feature engineering
   - Try regularization (Ridge/Lasso)

4. **High RMSE**
   - Normalize features
   - Remove outliers
   - Collect more data

### Error Messages

- **`KeyError: 'column_name'`**: Column names may differ in your dataset
- **`ValueError: shapes not aligned`**: Feature mismatch between train/test
- **`MemoryError`**: Reduce dataset size or use sampling

## 🤝 Contributing

Improvements welcome:
- Additional visualizations
- Advanced models (polynomial, ensemble)
- Cross-validation
- Hyperparameter tuning
- Web interface

## 📝 Best Practices

1. **Always split data** before any analysis
2. **Scale features** for linear regression
3. **Check residuals** to validate model assumptions
4. **Use cross-validation** for robust estimates
5. **Document preprocessing** for reproducibility
6. **Version control** models and data

## 📄 License

This project is for educational and commercial use.

## 👥 Author

Educational Analytics Team

## 🙏 Acknowledgments

- Kaggle for the Student Performance Factors dataset
- scikit-learn for machine learning tools
- matplotlib and seaborn for visualizations

## 📧 Support

For questions or issues:
1. Check this README
2. Review the code comments
3. Examine generated visualizations
4. Consult scikit-learn documentation

---

**Happy Learning! 📚📊🎓**