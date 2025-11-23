"""
Student Performance Prediction - Step 4: Linear Regression Model Training
Author: Educational Analytics Team
Purpose: Train linear regression model and make predictions
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_squared_error, mean_absolute_error, 
                             r2_score, mean_absolute_percentage_error)
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD TRAIN-TEST DATA
# ============================================================================
print("="*80)
print("STUDENT PERFORMANCE PREDICTION - LINEAR REGRESSION MODEL")
print("="*80)

# Load training and test data
X_train = pd.read_csv('data/X_train.csv')
y_train = pd.read_csv('data/y_train.csv').values.ravel()
X_test = pd.read_csv('data/X_test.csv')
y_test = pd.read_csv('data/y_test.csv').values.ravel()

# Load metadata
with open('models/feature_names.json', 'r') as f:
    feature_info = json.load(f)

with open('data/split_info.json', 'r') as f:
    split_info = json.load(f)

target_col = feature_info['target_column']
study_col = feature_info.get('study_hours_column', 'Hours_Studied')

print(f"\nLoaded Data:")
print(f"  Training Set: {X_train.shape}")
print(f"  Test Set: {X_test.shape}")
print(f"  Target Variable: {target_col}")
print(f"  Number of Features: {X_train.shape[1]}")

# ============================================================================
# 2. TRAIN LINEAR REGRESSION MODEL
# ============================================================================
print("\n1. Training Linear Regression Model")
print("-" * 80)

print("Initializing Linear Regression model...")
model = LinearRegression()

print("Training on training data...")
model.fit(X_train, y_train)

print("✓ Model training completed!")

# Model parameters
print(f"\nModel Parameters:")
print(f"  • Intercept: {model.intercept_:.4f}")
print(f"  • Number of Coefficients: {len(model.coef_)}")

# ============================================================================
# 3. FEATURE IMPORTANCE (Coefficients)
# ============================================================================
print("\n2. Feature Importance Analysis")
print("-" * 80)

# Create feature importance dataframe
feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Coefficient': model.coef_,
    'Abs_Coefficient': np.abs(model.coef_)
}).sort_values('Abs_Coefficient', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# Visualize feature importance
plt.figure(figsize=(12, 8))
top_features = feature_importance.head(15)
colors = ['green' if x > 0 else 'red' for x in top_features['Coefficient']]
plt.barh(range(len(top_features)), top_features['Coefficient'], color=colors, alpha=0.7)
plt.yticks(range(len(top_features)), top_features['Feature'])
plt.xlabel('Coefficient Value', fontsize=12)
plt.title('Top 15 Feature Coefficients (Linear Regression)', fontsize=14, fontweight='bold')
plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('visualizations/10_feature_importance.png', dpi=300, bbox_inches='tight')
print("\n✓ Feature importance plot saved")

# Save feature importance
feature_importance.to_csv('results/feature_importance.csv', index=False)
print("✓ Feature importance saved to results/feature_importance.csv")

# ============================================================================
# 4. MAKE PREDICTIONS
# ============================================================================
print("\n3. Making Predictions")
print("-" * 80)

# Predictions on training set
y_train_pred = model.predict(X_train)
print(f"Training predictions: {len(y_train_pred)} samples")

# Predictions on test set
y_test_pred = model.predict(X_test)
print(f"Test predictions: {len(y_test_pred)} samples")

print("\nSample Predictions (Test Set):")
sample_df = pd.DataFrame({
    'Actual': y_test[:5],
    'Predicted': y_test_pred[:5],
    'Difference': y_test[:5] - y_test_pred[:5]
})
print(sample_df.to_string(index=False))

# ============================================================================
# 5. EVALUATE MODEL PERFORMANCE
# ============================================================================
print("\n4. Model Performance Evaluation")
print("-" * 80)

# Training set metrics
train_mse = mean_squared_error(y_train, y_train_pred)
train_rmse = np.sqrt(train_mse)
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)
train_mape = mean_absolute_percentage_error(y_train, y_train_pred) * 100

print("Training Set Performance:")
print(f"  • Mean Squared Error (MSE): {train_mse:.4f}")
print(f"  • Root Mean Squared Error (RMSE): {train_rmse:.4f}")
print(f"  • Mean Absolute Error (MAE): {train_mae:.4f}")
print(f"  • R² Score: {train_r2:.4f}")
print(f"  • Mean Absolute Percentage Error (MAPE): {train_mape:.2f}%")

# Test set metrics
test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)
test_mape = mean_absolute_percentage_error(y_test, y_test_pred) * 100

print("\nTest Set Performance:")
print(f"  • Mean Squared Error (MSE): {test_mse:.4f}")
print(f"  • Root Mean Squared Error (RMSE): {test_rmse:.4f}")
print(f"  • Mean Absolute Error (MAE): {test_mae:.4f}")
print(f"  • R² Score: {test_r2:.4f}")
print(f"  • Mean Absolute Percentage Error (MAPE): {test_mape:.2f}%")

# Interpret R² score
print(f"\nModel Interpretation:")
print(f"  • The model explains {test_r2*100:.2f}% of variance in {target_col}")
print(f"  • Average prediction error: ±{test_mae:.2f} points")
print(f"  • RMSE: {test_rmse:.2f} points")

if test_r2 > 0.8:
    print("  • Model Quality: Excellent")
elif test_r2 > 0.6:
    print("  • Model Quality: Good")
elif test_r2 > 0.4:
    print("  • Model Quality: Fair")
else:
    print("  • Model Quality: Needs Improvement")

# Check for overfitting
r2_diff = train_r2 - test_r2
if r2_diff > 0.1:
    print(f"\n⚠️  Warning: Possible overfitting (Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f})")
else:
    print(f"\n✓ Good generalization (Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f})")

# ============================================================================
# 6. VISUALIZE PREDICTIONS
# ============================================================================
print("\n5. Visualizing Predictions")
print("-" * 80)

# Create comprehensive visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Actual vs Predicted (Test Set)
axes[0, 0].scatter(y_test, y_test_pred, alpha=0.5, color='steelblue', s=50)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                'r--', linewidth=2, label='Perfect Prediction')
axes[0, 0].set_xlabel(f'Actual {target_col}', fontsize=11)
axes[0, 0].set_ylabel(f'Predicted {target_col}', fontsize=11)
axes[0, 0].set_title('Actual vs Predicted Scores (Test Set)', fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)
axes[0, 0].text(0.05, 0.95, f'R² = {test_r2:.4f}\nRMSE = {test_rmse:.2f}', 
                transform=axes[0, 0].transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 2: Residuals (Prediction Errors)
residuals = y_test - y_test_pred
axes[0, 1].scatter(y_test_pred, residuals, alpha=0.5, color='coral', s=50)
axes[0, 1].axhline(y=0, color='black', linestyle='--', linewidth=2)
axes[0, 1].set_xlabel(f'Predicted {target_col}', fontsize=11)
axes[0, 1].set_ylabel('Residuals (Actual - Predicted)', fontsize=11)
axes[0, 1].set_title('Residual Plot', fontsize=12, fontweight='bold')
axes[0, 1].grid(alpha=0.3)

# Plot 3: Residual Distribution
axes[1, 0].hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='lightgreen')
axes[1, 0].axvline(residuals.mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {residuals.mean():.2f}')
axes[1, 0].set_xlabel('Residuals', fontsize=11)
axes[1, 0].set_ylabel('Frequency', fontsize=11)
axes[1, 0].set_title('Distribution of Prediction Errors', fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# Plot 4: Prediction Error by Sample Index
axes[1, 1].plot(range(len(y_test)), residuals, 'o-', alpha=0.6, color='purple', markersize=4)
axes[1, 1].axhline(y=0, color='black', linestyle='--', linewidth=2)
axes[1, 1].fill_between(range(len(y_test)), residuals, 0, alpha=0.3, color='purple')
axes[1, 1].set_xlabel('Sample Index', fontsize=11)
axes[1, 1].set_ylabel('Prediction Error', fontsize=11)
axes[1, 1].set_title('Prediction Errors Across Test Samples', fontsize=12, fontweight='bold')
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/11_prediction_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Prediction analysis plot saved")

# Additional visualization: Q-Q plot for residuals
from scipy import stats

plt.figure(figsize=(8, 6))
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q Plot (Residuals Normality Check)', fontsize=14, fontweight='bold')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('visualizations/12_qq_plot.png', dpi=300, bbox_inches='tight')
print("✓ Q-Q plot saved")

# ============================================================================
# 7. STUDY HOURS vs EXAM SCORE VISUALIZATION
# ============================================================================
print("\n6. Study Hours Impact Analysis")
print("-" * 80)

# If we have the original unscaled data with study hours
try:
    # Load original encoded data to get actual study hours
    X_encoded = pd.read_csv('data/X_encoded.csv')
    y_original = pd.read_csv('data/y_target.csv').values.ravel()
    
    if study_col in X_encoded.columns:
        plt.figure(figsize=(12, 6))
        
        # Scatter plot with predictions
        plt.scatter(X_encoded[study_col], y_original, alpha=0.4, label='Actual Scores', 
                   color='steelblue', s=50)
        
        # Create a smooth line for predictions
        study_hours_range = np.linspace(X_encoded[study_col].min(), 
                                       X_encoded[study_col].max(), 100)
        
        # We need to create a full feature set for prediction
        # For simplicity, use mean values for other features
        X_mean = X_encoded.mean()
        X_for_pred = pd.DataFrame([X_mean] * len(study_hours_range))
        X_for_pred[study_col] = study_hours_range
        
        # Scale the features
        with open('models/feature_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        X_scaled_pred = scaler.transform(X_for_pred)
        
        predictions = model.predict(X_scaled_pred)
        
        plt.plot(study_hours_range, predictions, 'r-', linewidth=3, 
                label='Model Prediction', alpha=0.8)
        
        plt.xlabel(f'{study_col}', fontsize=12)
        plt.ylabel(f'{target_col}', fontsize=12)
        plt.title(f'Impact of {study_col} on {target_col}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('visualizations/13_study_hours_impact.png', dpi=300, bbox_inches='tight')
        print("✓ Study hours impact plot saved")
        
        # Calculate the coefficient for study hours
        if study_col in feature_importance['Feature'].values:
            study_coef = feature_importance[feature_importance['Feature'] == study_col]['Coefficient'].values[0]
            print(f"\n{study_col} Coefficient: {study_coef:.4f}")
            print(f"  → Each additional study hour changes exam score by {study_coef:.4f} points (scaled)")
except Exception as e:
    print(f"Could not create study hours impact plot: {e}")

# ============================================================================
# 8. SAVE MODEL AND RESULTS
# ============================================================================
print("\n7. Saving Model and Results")
print("-" * 80)

# Save trained model
with open('models/linear_regression_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("✓ Saved: models/linear_regression_model.pkl")

# Save predictions
predictions_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_test_pred,
    'Residual': residuals,
    'Absolute_Error': np.abs(residuals)
})
predictions_df.to_csv('results/test_predictions.csv', index=False)
print("✓ Saved: results/test_predictions.csv")

# Save performance metrics
performance_metrics = {
    'model_type': 'Linear Regression',
    'training_samples': len(X_train),
    'test_samples': len(X_test),
    'n_features': X_train.shape[1],
    'train_metrics': {
        'mse': float(train_mse),
        'rmse': float(train_rmse),
        'mae': float(train_mae),
        'r2_score': float(train_r2),
        'mape': float(train_mape)
    },
    'test_metrics': {
        'mse': float(test_mse),
        'rmse': float(test_rmse),
        'mae': float(test_mae),
        'r2_score': float(test_r2),
        'mape': float(test_mape)
    },
    'model_coefficients': {
        'intercept': float(model.intercept_),
        'n_coefficients': len(model.coef_)
    }
}

with open('results/model_performance.json', 'w') as f:
    json.dump(performance_metrics, f, indent=4)
print("✓ Saved: results/model_performance.json")

# ============================================================================
# 9. FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("MODEL TRAINING SUMMARY")
print("="*80)

print(f"""
Model: Linear Regression
Target Variable: {target_col}
Training Samples: {len(X_train)}
Test Samples: {len(X_test)}
Features: {X_train.shape[1]}

Performance Metrics (Test Set):
  • R² Score: {test_r2:.4f} ⭐
    → Explains {test_r2*100:.2f}% of variance in exam scores
  
  • RMSE: {test_rmse:.4f}
    → Average prediction error magnitude
  
  • MAE: {test_mae:.4f}
    → Average absolute prediction error
  
  • MAPE: {test_mape:.2f}%
    → Average percentage error

Model Quality: {
    'Excellent (R² > 0.8)' if test_r2 > 0.8 else
    'Good (R² > 0.6)' if test_r2 > 0.6 else
    'Fair (R² > 0.4)' if test_r2 > 0.4 else
    'Needs Improvement (R² < 0.4)'
}

Generalization: {
    '✓ Good (no significant overfitting)' if r2_diff <= 0.1 else
    '⚠️  Possible overfitting detected'
}

Top 3 Most Important Features:
{chr(10).join([f'  {i+1}. {row["Feature"]}: {row["Coefficient"]:.4f}' 
               for i, row in feature_importance.head(3).iterrows()])}

Saved Artifacts:
  ✓ Trained model (models/linear_regression_model.pkl)
  ✓ Test predictions (results/test_predictions.csv)
  ✓ Performance metrics (results/model_performance.json)
  ✓ Feature importance (results/feature_importance.csv)
  ✓ Visualizations (visualizations/*.png)

Model Interpretation:
  • The model can predict student exam scores based on study hours
    and other factors with {test_r2*100:.1f}% accuracy
  • Average prediction error: ±{test_mae:.2f} points
  • Suitable for: Educational planning, performance forecasting
  
Next Steps:
  1. Deploy model for production use
  2. Monitor predictions on new data
  3. Consider advanced models (Ridge, Lasso) if needed
  4. Collect more data to improve accuracy
""")

print("="*80)
print("LINEAR REGRESSION MODEL COMPLETED SUCCESSFULLY!")
print("="*80)

# Create results directory if needed
import os
os.makedirs('results', exist_ok=True)