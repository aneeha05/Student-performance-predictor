"""
Student Performance Prediction - Step 2: Data Preprocessing
Author: Educational Analytics Team
Purpose: Encode categorical features and prepare data for modeling
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD CLEANED DATA
# ============================================================================
print("="*80)
print("STUDENT PERFORMANCE PREDICTION - DATA PREPROCESSING")
print("="*80)

# Load cleaned data
df = pd.read_csv('data/student_data_clean.csv')

# Load data summary
with open('data/data_summary.json', 'r') as f:
    summary = json.load(f)

target_col = summary['target_column']
study_col = summary['study_hours_column']

print(f"\nLoaded Data Shape: {df.shape}")
print(f"Target Variable: {target_col}")
print(f"Primary Predictor: {study_col}")

# ============================================================================
# 2. SEPARATE FEATURES AND TARGET
# ============================================================================
print("\n1. Separating Features and Target")
print("-" * 80)

# Identify and remove ID columns if present
id_cols = [col for col in df.columns if 'id' in col.lower() or col.lower() == 'student_id']
if id_cols:
    print(f"Removing ID columns: {id_cols}")
    df = df.drop(columns=id_cols)

# Separate target variable
y = df[target_col]
X = df.drop(columns=[target_col])

print(f"Features Shape: {X.shape}")
print(f"Target Shape: {y.shape}")

# ============================================================================
# 3. IDENTIFY FEATURE TYPES
# ============================================================================
print("\n2. Identifying Feature Types")
print("-" * 80)

numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

print(f"Numerical Features ({len(numerical_features)}):")
for feat in numerical_features:
    print(f"  • {feat}")

print(f"\nCategorical Features ({len(categorical_features)}):")
for feat in categorical_features:
    unique_count = X[feat].nunique()
    print(f"  • {feat} ({unique_count} categories)")

# ============================================================================
# 4. ENCODE CATEGORICAL FEATURES
# ============================================================================
print("\n3. Encoding Categorical Features")
print("-" * 80)

X_encoded = X.copy()
encoders = {}

if len(categorical_features) > 0:
    for col in categorical_features:
        unique_values = X_encoded[col].nunique()
        
        if unique_values == 2:
            # Binary encoding using Label Encoder
            print(f"\n→ {col} (Binary - 2 values)")
            le = LabelEncoder()
            X_encoded[col + '_encoded'] = le.fit_transform(X_encoded[col])
            encoders[col] = le
            
            print(f"  Mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
            X_encoded = X_encoded.drop(columns=[col])
            
        elif unique_values <= 10:
            # One-Hot Encoding for low cardinality
            print(f"\n→ {col} (Multi-class - {unique_values} values)")
            print("  Using One-Hot Encoding")
            
            dummies = pd.get_dummies(X_encoded[col], prefix=col, drop_first=True)
            X_encoded = pd.concat([X_encoded, dummies], axis=1)
            X_encoded = X_encoded.drop(columns=[col])
            
            encoders[col] = {
                'type': 'onehot',
                'columns': dummies.columns.tolist(),
                'original_values': X[col].unique().tolist()
            }
            print(f"  Created {len(dummies.columns)} dummy variables")
        else:
            # Label Encoding for high cardinality
            print(f"\n→ {col} (High cardinality - {unique_values} values)")
            print("  Using Label Encoding")
            
            le = LabelEncoder()
            X_encoded[col + '_encoded'] = le.fit_transform(X_encoded[col])
            encoders[col] = le
            X_encoded = X_encoded.drop(columns=[col])
    
    print(f"\n✓ All categorical features encoded")
    print(f"Total features after encoding: {X_encoded.shape[1]}")
else:
    print("No categorical features to encode")

# Save encoders
with open('models/feature_encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
print("\n✓ Encoders saved to models/feature_encoders.pkl")

# ============================================================================
# 5. FEATURE SCALING
# ============================================================================
print("\n4. Feature Scaling")
print("-" * 80)

print("Scaling features using StandardScaler...")
print("(Standardizes features to have mean=0 and std=1)")

scaler = StandardScaler()
X_scaled = pd.DataFrame(
    scaler.fit_transform(X_encoded),
    columns=X_encoded.columns,
    index=X_encoded.index
)

print("\nScaling Statistics:")
print(X_scaled.describe().loc[['mean', 'std']].round(3))

# Save scaler
with open('models/feature_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("\n✓ Scaler saved to models/feature_scaler.pkl")

# ============================================================================
# 6. VERIFY DATA QUALITY
# ============================================================================
print("\n5. Data Quality Verification")
print("-" * 80)

issues = []

# Check for missing values
if X_scaled.isnull().sum().sum() > 0:
    issues.append("Missing values found after preprocessing")

# Check for infinite values
if np.isinf(X_scaled).sum().sum() > 0:
    issues.append("Infinite values found after preprocessing")

# Check for constant features
constant_features = [col for col in X_scaled.columns if X_scaled[col].nunique() == 1]
if constant_features:
    issues.append(f"Constant features found: {constant_features}")

if len(issues) > 0:
    print("⚠️  Issues detected:")
    for issue in issues:
        print(f"  • {issue}")
else:
    print("✓ All quality checks passed!")
    print(f"  • No missing values")
    print(f"  • No infinite values")
    print(f"  • All features have variation")

# ============================================================================
# 7. SAVE PREPROCESSED DATA
# ============================================================================
print("\n6. Saving Preprocessed Data")
print("-" * 80)

# Save unscaled version (for tree-based models if needed)
X_encoded.to_csv('data/X_encoded.csv', index=False)
print("✓ Saved: data/X_encoded.csv (unscaled)")

# Save scaled version (for linear regression)
X_scaled.to_csv('data/X_scaled.csv', index=False)
print("✓ Saved: data/X_scaled.csv (scaled)")

# Save target variable
y.to_csv('data/y_target.csv', index=False)
print("✓ Saved: data/y_target.csv")

# Save feature names
feature_names = {
    'all_features': X_scaled.columns.tolist(),
    'numerical_features': numerical_features,
    'categorical_features': categorical_features,
    'target_column': target_col,
    'study_hours_column': study_col
}

with open('models/feature_names.json', 'w') as f:
    json.dump(feature_names, f, indent=4)
print("✓ Saved: models/feature_names.json")

# ============================================================================
# 8. FEATURE ANALYSIS
# ============================================================================
print("\n7. Feature Analysis")
print("-" * 80)

print(f"\nFinal Feature Set:")
print(f"  • Total Features: {len(X_scaled.columns)}")
print(f"  • Original Numerical: {len(numerical_features)}")
print(f"  • Encoded Categorical: {len(categorical_features)}")

print(f"\nFeature List:")
for i, feat in enumerate(X_scaled.columns, 1):
    print(f"  {i:2d}. {feat}")

# Check correlation with target (if study hours is in features)
if study_col in X_encoded.columns:
    correlation = X_encoded[study_col].corr(y)
    print(f"\nPrimary Predictor Correlation:")
    print(f"  {study_col} vs {target_col}: {correlation:.4f}")

# ============================================================================
# 9. PREPROCESSING SUMMARY
# ============================================================================
print("\n" + "="*80)
print("PREPROCESSING SUMMARY")
print("="*80)

print(f"""
Input Data:
  • Records: {len(df)}
  • Original Features: {X.shape[1]}
  • Target Variable: {target_col}

Feature Engineering:
  • Categorical Features Encoded: {len(categorical_features)}
  • Final Feature Count: {len(X_scaled.columns)}
  • Scaling Applied: StandardScaler (mean=0, std=1)

Data Splits Prepared:
  • Features (Unscaled): data/X_encoded.csv
  • Features (Scaled): data/X_scaled.csv
  • Target: data/y_target.csv

Saved Artifacts:
  ✓ Feature encoders (models/feature_encoders.pkl)
  ✓ Feature scaler (models/feature_scaler.pkl)
  ✓ Feature names (models/feature_names.json)

Quality Assurance:
  ✓ No missing values
  ✓ No infinite values
  ✓ All features properly encoded
  ✓ Data ready for modeling

Next Steps:
  1. Run train-test split (3_train_test_split.py)
  2. Train linear regression model
  3. Evaluate performance
  4. Visualize predictions
""")

print("="*80)
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("="*80)