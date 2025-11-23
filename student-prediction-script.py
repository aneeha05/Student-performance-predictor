"""
Student Performance Prediction - Step 5: Make Predictions on New Data
Author: Educational Analytics Team
Purpose: Use trained model to predict exam scores for new students
"""

import pandas as pd
import numpy as np
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD TRAINED MODEL AND PREPROCESSING ARTIFACTS
# ============================================================================
print("="*80)
print("STUDENT PERFORMANCE PREDICTION - INFERENCE SYSTEM")
print("="*80)

print("\nLoading trained model and preprocessing artifacts...")

# Load model
with open('models/linear_regression_model.pkl', 'rb') as f:
    model = pickle.load(f)
print("✓ Model loaded")

# Load feature scaler
with open('models/feature_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
print("✓ Scaler loaded")

# Load feature encoders
with open('models/feature_encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)
print("✓ Encoders loaded")

# Load feature names
with open('models/feature_names.json', 'r') as f:
    feature_info = json.load(f)
print("✓ Feature info loaded")

# Load performance metrics
with open('results/model_performance.json', 'r') as f:
    performance = json.load(f)
print("✓ Performance metrics loaded")

target_col = feature_info['target_column']
all_features = feature_info['all_features']

print(f"\nModel Information:")
print(f"  • Target: {target_col}")
print(f"  • Features: {len(all_features)}")
print(f"  • Test R² Score: {performance['test_metrics']['r2_score']:.4f}")
print(f"  • Test RMSE: {performance['test_metrics']['rmse']:.4f}")

# ============================================================================
# 2. PREPROCESSING FUNCTION FOR NEW DATA
# ============================================================================

def preprocess_new_student(student_data):
    """
    Preprocess new student data for prediction
    
    Parameters:
    - student_data: dict or DataFrame with student information
    
    Returns:
    - Preprocessed and scaled features ready for prediction
    """
    # Convert dict to DataFrame if needed
    if isinstance(student_data, dict):
        df = pd.DataFrame([student_data])
    else:
        df = student_data.copy()
    
    # Remove target column if present
    if target_col in df.columns:
        df = df.drop(columns=[target_col])
    
    # Remove ID columns if present
    id_cols = [col for col in df.columns if 'id' in col.lower()]
    if id_cols:
        df = df.drop(columns=id_cols)
    
    # Encode categorical features
    for col, encoder in encoders.items():
        if col in df.columns:
            if isinstance(encoder, dict):
                # One-hot encoding
                if encoder['type'] == 'onehot':
                    dummies = pd.get_dummies(df[col], prefix=col)
                    # Ensure all expected columns exist
                    for dummy_col in encoder['columns']:
                        if dummy_col not in dummies.columns:
                            dummies[dummy_col] = 0
                    dummies = dummies[encoder['columns']]
                    df = pd.concat([df, dummies], axis=1)
                    df = df.drop(columns=[col])
            else:
                # Label encoding
                df[col + '_encoded'] = encoder.transform(df[col])
                df = df.drop(columns=[col])
    
    # Ensure all required features exist
    for feat in all_features:
        if feat not in df.columns:
            df[feat] = 0
    
    # Select only required features in correct order
    df = df[all_features]
    
    # Scale features
    df_scaled = scaler.transform(df)
    
    return df_scaled

# ============================================================================
# 3. PREDICTION FUNCTION
# ============================================================================

def predict_exam_score(student_data):
    """
    Predict exam score for a student
    
    Parameters:
    - student_data: dict or DataFrame with student information
    
    Returns:
    - Predicted exam score
    """
    # Preprocess data
    X_processed = preprocess_new_student(student_data)
    
    # Make prediction
    prediction = model.predict(X_processed)
    
    return prediction[0]

# ============================================================================
# 4. EXAMPLE USAGE - SINGLE STUDENT
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 1: Predict Score for Single Student")
print("="*80)

# Create example student data
# Note: Adjust these fields based on your actual dataset columns
sample_student = {
    'Hours_Studied': 25,
    'Attendance': 85,
    'Parental_Involvement': 'Medium',
    'Access_to_Resources': 'Medium',
    'Extracurricular_Activities': 'Yes',
    'Sleep_Hours': 7,
    'Previous_Scores': 75,
    'Motivation_Level': 'High',
    'Internet_Access': 'Yes',
    'Tutoring_Sessions': 3,
    'Family_Income': 'Medium',
    'Teacher_Quality': 'High',
    'School_Type': 'Public',
    'Peer_Influence': 'Positive',
    'Physical_Activity': 4,
    'Learning_Disabilities': 'No',
    'Parental_Education_Level': 'College',
    'Distance_from_Home': 'Near',
    'Gender': 'Male'
}

print("\nSample Student Profile:")
print("-" * 80)
for key, value in list(sample_student.items())[:10]:  # Show first 10 fields
    print(f"  • {key:30s}: {value}")
print("  ...")

try:
    predicted_score = predict_exam_score(sample_student)
    print(f"\n🎯 Predicted {target_col}: {predicted_score:.2f}")
    
    # Confidence interval (based on RMSE)
    rmse = performance['test_metrics']['rmse']
    print(f"\nConfidence Interval (±1 RMSE):")
    print(f"  • Lower Bound: {predicted_score - rmse:.2f}")
    print(f"  • Upper Bound: {predicted_score + rmse:.2f}")
    
except Exception as e:
    print(f"\n⚠️  Error making prediction: {e}")
    print("Note: Adjust sample_student fields to match your dataset columns")

# ============================================================================
# 5. EXAMPLE USAGE - BATCH PREDICTIONS
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 2: Batch Predictions for Multiple Students")
print("="*80)

# Load test data for demonstration
try:
    X_test = pd.read_csv('data/X_test.csv')
    y_test = pd.read_csv('data/y_test.csv').values.ravel()
    
    # Get 5 random samples
    sample_indices = np.random.choice(len(X_test), min(5, len(X_test)), replace=False)
    X_sample = X_test.iloc[sample_indices]
    y_sample = y_test[sample_indices]
    
    # Make predictions
    predictions = model.predict(X_sample)
    
    # Create results dataframe
    results = pd.DataFrame({
        'Student_ID': [f'Student_{i+1}' for i in range(len(predictions))],
        'Actual_Score': y_sample,
        'Predicted_Score': predictions,
        'Difference': y_sample - predictions,
        'Absolute_Error': np.abs(y_sample - predictions)
    })
    
    print("\nBatch Prediction Results:")
    print("-" * 80)
    print(results.to_string(index=False))
    
    avg_error = results['Absolute_Error'].mean()
    print(f"\nAverage Prediction Error: {avg_error:.2f} points")
    
except Exception as e:
    print(f"Could not load test data: {e}")

# ============================================================================
# 6. SCENARIO ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 3: Scenario Analysis - Impact of Study Hours")
print("="*80)

print("\nAnalyzing how study hours affect exam score...")
print("(keeping all other factors constant)")

try:
    # Create base student profile
    base_student = sample_student.copy()
    
    # Test different study hour scenarios
    study_hours_scenarios = [5, 10, 15, 20, 25, 30]
    study_col_name = 'Hours_Studied'
    
    if study_col_name in base_student:
        print(f"\n{study_col_name:>15s} | Predicted Score | Change")
        print("-" * 50)
        
        previous_score = None
        for hours in study_hours_scenarios:
            base_student[study_col_name] = hours
            predicted = predict_exam_score(base_student)
            
            change_str = ""
            if previous_score is not None:
                change = predicted - previous_score
                change_str = f"({change:+.2f})"
            
            print(f"{hours:>15d} | {predicted:>15.2f} | {change_str:>10s}")
            previous_score = predicted
        
        print("\nInsight: More study hours generally lead to better exam scores!")
    else:
        print(f"Study hours column '{study_col_name}' not found in sample data")
        
except Exception as e:
    print(f"Error in scenario analysis: {e}")

# ============================================================================
# 7. PERFORMANCE THRESHOLD ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 4: Grade Classification")
print("="*80)

def classify_performance(score):
    """Classify exam score into grade categories"""
    if score >= 90:
        return 'A (Excellent)'
    elif score >= 80:
        return 'B (Good)'
    elif score >= 70:
        return 'C (Average)'
    elif score >= 60:
        return 'D (Below Average)'
    else:
        return 'F (Failing)'

print("\nPredicting performance categories for different student profiles...")

try:
    profiles = [
        {'name': 'High Performer', 'Hours_Studied': 30, 'Attendance': 95},
        {'name': 'Average Student', 'Hours_Studied': 15, 'Attendance': 75},
        {'name': 'Struggling Student', 'Hours_Studied': 5, 'Attendance': 60}
    ]
    
    print(f"\n{'Profile':<20s} | Predicted Score | Grade")
    print("-" * 55)
    
    for profile in profiles:
        student = sample_student.copy()
        student.update({k: v for k, v in profile.items() if k != 'name'})
        
        try:
            predicted = predict_exam_score(student)
            grade = classify_performance(predicted)
            print(f"{profile['name']:<20s} | {predicted:>15.2f} | {grade}")
        except:
            print(f"{profile['name']:<20s} | {'Error':>15s} | -")
            
except Exception as e:
    print(f"Error in grade classification: {e}")

# ============================================================================
# 8. SAVE PREDICTION TEMPLATE
# ============================================================================
print("\n" + "="*80)
print("Creating Prediction Template")
print("="*80)

# Create a template CSV for users to fill in
template_data = {key: [''] for key in sample_student.keys()}
template_df = pd.DataFrame(template_data)
template_df.to_csv('data/prediction_template.csv', index=False)
print("✓ Saved: data/prediction_template.csv")
print("  → Fill this template with student data for batch predictions")

# ============================================================================
# 9. USAGE INSTRUCTIONS
# ============================================================================
print("\n" + "="*80)
print("USAGE GUIDE FOR PREDICTIONS")
print("="*80)

print("""
How to Use This Prediction System:

1. For Single Student Prediction:
   ```python
   student = {
       'Hours_Studied': 20,
       'Attendance': 85,
       # ... other features
   }
   score = predict_exam_score(student)
   print(f"Predicted Score: {score:.2f}")
   ```

2. For Batch Predictions:
   • Fill the template: data/prediction_template.csv
   • Load it: df = pd.read_csv('prediction_template.csv')
   • Predict: df['Predicted_Score'] = df.apply(predict_exam_score, axis=1)

3. For API Integration:
   ```python
   from flask import Flask, request, jsonify
   
   @app.route('/predict', methods=['POST'])
   def predict_api():
       data = request.json
       prediction = predict_exam_score(data)
       return jsonify({'predicted_score': float(prediction)})
   ```

4. Important Notes:
   • Ensure all required features are provided
   • Categorical values must match training data format
   • Predictions are based on model's learned patterns
   • Confidence interval: ±{rmse:.2f} points (RMSE)

Model Performance Summary:
  • R² Score: {performance['test_metrics']['r2_score']:.4f}
  • RMSE: {performance['test_metrics']['rmse']:.4f}
  • MAE: {performance['test_metrics']['mae']:.4f}
  • Explains {performance['test_metrics']['r2_score']*100:.1f}% of variance in exam scores

For questions or issues, refer to the documentation.
""".format(rmse=performance['test_metrics']['rmse']))

print("="*80)
print("PREDICTION SYSTEM READY!")
print("="*80)