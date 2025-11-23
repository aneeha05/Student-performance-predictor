"""
Student Performance Prediction - Step 3: Train-Test Split
Author: Educational Analytics Team
Purpose: Split data into training and testing sets
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD PREPROCESSED DATA
# ============================================================================
print("="*80)
print("STUDENT PERFORMANCE PREDICTION - TRAIN-TEST SPLIT")
print("="*80)

# Load preprocessed data (using scaled version for linear regression)
X = pd.read_csv('data/X_scaled.csv')
y = pd.read_csv('data/y_target.csv').values.ravel()

# Load feature names
with open('models/feature_names.json', 'r') as f:
    feature_info = json.load(f)

target_col = feature_info['target_column']

print(f"\nLoaded Data:")
print(f"  Features Shape: {X.shape}")
print(f"  Target Shape: {y.shape}")
print(f"  Target Variable: {target_col}")

# ============================================================================
# 2. ANALYZE TARGET DISTRIBUTION
# ============================================================================
print("\n1. Target Variable Distribution")
print("-" * 80)

print(f"Statistics for {target_col}:")
print(f"  • Mean: {y.mean():.2f}")
print(f"  • Median: {np.median(y):.2f}")
print(f"  • Std Dev: {y.std():.2f}")
print(f"  • Min: {y.min():.2f}")
print(f"  • Max: {y.max():.2f}")
print(f"  • Range: {y.max() - y.min():.2f}")

# ============================================================================
# 3. TRAIN-TEST SPLIT
# ============================================================================
print("\n2. Splitting Data into Train and Test Sets")
print("-" * 80)

# 80-20 split (standard for regression tasks)
test_size = 0.2
random_state = 42

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=test_size,
    random_state=random_state,
    shuffle=True
)

print(f"Split Configuration:")
print(f"  • Test Size: {test_size*100:.0f}%")
print(f"  • Random State: {random_state}")
print(f"  • Shuffle: Yes")

print(f"\nResulting Splits:")
print(f"  Training Set: {X_train.shape[0]} samples ({(len(X_train)/len(X))*100:.1f}%)")
print(f"  Test Set: {X_test.shape[0]} samples ({(len(X_test)/len(X))*100:.1f}%)")

# ============================================================================
# 4. VERIFY SPLIT QUALITY
# ============================================================================
print("\n3. Verifying Split Quality")
print("-" * 80)

print("Target Distribution Comparison:")
print(f"\n  Full Dataset:")
print(f"    Mean: {y.mean():.2f}, Std: {y.std():.2f}")

print(f"\n  Training Set:")
print(f"    Mean: {y_train.mean():.2f}, Std: {y_train.std():.2f}")

print(f"\n  Test Set:")
print(f"    Mean: {y_test.mean():.2f}, Std: {y_test.std():.2f}")

# Check if distributions are similar
mean_diff = abs(y_train.mean() - y_test.mean())
std_diff = abs(y_train.std() - y_test.std())

if mean_diff < y.std() * 0.1 and std_diff < y.std() * 0.1:
    print("\n✓ Train and test distributions are similar (good split)")
else:
    print("\n⚠️  Train and test distributions differ (may need stratified split)")

# ============================================================================
# 5. VISUALIZE SPLIT DISTRIBUTIONS
# ============================================================================
print("\n4. Visualizing Split Distributions")
print("-" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Training set distribution
axes[0, 0].hist(y_train, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
axes[0, 0].axvline(y_train.mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {y_train.mean():.2f}')
axes[0, 0].set_xlabel(target_col)
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title(f'Training Set Distribution ({len(y_train)} samples)', 
                     fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Plot 2: Test set distribution
axes[0, 1].hist(y_test, bins=30, edgecolor='black', alpha=0.7, color='coral')
axes[0, 1].axvline(y_test.mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {y_test.mean():.2f}')
axes[0, 1].set_xlabel(target_col)
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title(f'Test Set Distribution ({len(y_test)} samples)', 
                     fontsize=12, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

# Plot 3: Box plot comparison
data_for_box = pd.DataFrame({
    'Dataset': ['Train']*len(y_train) + ['Test']*len(y_test),
    'Score': np.concatenate([y_train, y_test])
})
sns.boxplot(x='Dataset', y='Score', data=data_for_box, ax=axes[1, 0], palette='Set2')
axes[1, 0].set_title('Distribution Comparison (Box Plot)', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel(target_col)
axes[1, 0].grid(axis='y', alpha=0.3)

# Plot 4: Violin plot comparison
sns.violinplot(x='Dataset', y='Score', data=data_for_box, ax=axes[1, 1], palette='Set3')
axes[1, 1].set_title('Distribution Comparison (Violin Plot)', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel(target_col)
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/9_train_test_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Distribution comparison plot saved")

# ============================================================================
# 6. FEATURE STATISTICS COMPARISON
# ============================================================================
print("\n5. Feature Statistics Comparison")
print("-" * 80)

print("Comparing feature distributions between train and test sets...")

# Calculate mean absolute difference for each feature
feature_diffs = []
for col in X.columns:
    train_mean = X_train[col].mean()
    test_mean = X_test[col].mean()
    diff = abs(train_mean - test_mean)
    feature_diffs.append({
        'Feature': col,
        'Train_Mean': train_mean,
        'Test_Mean': test_mean,
        'Abs_Diff': diff
    })

diff_df = pd.DataFrame(feature_diffs).sort_values('Abs_Diff', ascending=False)

print("\nTop 5 features with largest distribution differences:")
print(diff_df.head().to_string(index=False))

if diff_df['Abs_Diff'].max() < 0.2:
    print("\n✓ All features have similar distributions in train and test sets")
else:
    print("\n⚠️  Some features show notable differences (this is normal with random splits)")

# ============================================================================
# 7. SAVE TRAIN-TEST SPLITS
# ============================================================================
print("\n6. Saving Train-Test Splits")
print("-" * 80)

# Save training data
X_train.to_csv('data/X_train.csv', index=False)
pd.Series(y_train, name=target_col).to_csv('data/y_train.csv', index=False)
print("✓ Saved: data/X_train.csv")
print("✓ Saved: data/y_train.csv")

# Save test data
X_test.to_csv('data/X_test.csv', index=False)
pd.Series(y_test, name=target_col).to_csv('data/y_test.csv', index=False)
print("✓ Saved: data/X_test.csv")
print("✓ Saved: data/y_test.csv")

# Save split information
split_info = {
    'test_size': test_size,
    'random_state': random_state,
    'train_samples': len(X_train),
    'test_samples': len(X_test),
    'total_samples': len(X),
    'n_features': X.shape[1],
    'train_target_mean': float(y_train.mean()),
    'test_target_mean': float(y_test.mean()),
    'train_target_std': float(y_train.std()),
    'test_target_std': float(y_test.std())
}

with open('data/split_info.json', 'w') as f:
    json.dump(split_info, f, indent=4)
print("✓ Saved: data/split_info.json")

# ============================================================================
# 8. DATA READINESS CHECK
# ============================================================================
print("\n7. Data Readiness Check")
print("-" * 80)

checks = []

# Check 1: No missing values
if X_train.isnull().sum().sum() == 0 and X_test.isnull().sum().sum() == 0:
    checks.append(("No missing values", True))
else:
    checks.append(("No missing values", False))

# Check 2: Same features in train and test
if list(X_train.columns) == list(X_test.columns):
    checks.append(("Feature alignment", True))
else:
    checks.append(("Feature alignment", False))

# Check 3: Reasonable split sizes
if len(X_train) > 100 and len(X_test) > 20:
    checks.append(("Adequate sample sizes", True))
else:
    checks.append(("Adequate sample sizes", False))

# Check 4: Target variation in both sets
if y_train.std() > 0 and y_test.std() > 0:
    checks.append(("Target variation present", True))
else:
    checks.append(("Target variation present", False))

print("Readiness Checklist:")
for check_name, passed in checks:
    status = "✓" if passed else "✗"
    print(f"  {status} {check_name}")

all_passed = all(check[1] for check in checks)
if all_passed:
    print("\n✅ All checks passed! Data is ready for model training.")
else:
    print("\n⚠️  Some checks failed. Review data before proceeding.")

# ============================================================================
# 9. SUMMARY REPORT
# ============================================================================
print("\n" + "="*80)
print("TRAIN-TEST SPLIT SUMMARY")
print("="*80)

print(f"""
Dataset Split Configuration:
  • Split Ratio: {(1-test_size)*100:.0f}% Train / {test_size*100:.0f}% Test
  • Random State: {random_state}
  • Shuffle: Enabled

Resulting Datasets:
  Training Set:
    • Samples: {len(X_train)}
    • Features: {X_train.shape[1]}
    • Target Mean: {y_train.mean():.2f}
    • Target Std: {y_train.std():.2f}
  
  Test Set:
    • Samples: {len(X_test)}
    • Features: {X_test.shape[1]}
    • Target Mean: {y_test.mean():.2f}
    • Target Std: {y_test.std():.2f}

Distribution Quality:
  • Mean Difference: {mean_diff:.3f}
  • Std Difference: {std_diff:.3f}
  • Quality: {'Good' if mean_diff < y.std() * 0.1 else 'Acceptable'}

Saved Files:
  ✓ data/X_train.csv (Training features)
  ✓ data/y_train.csv (Training target)
  ✓ data/X_test.csv (Test features)
  ✓ data/y_test.csv (Test target)
  ✓ data/split_info.json (Split metadata)
  ✓ visualizations/9_train_test_distributions.png

Data Readiness: {'✅ READY' if all_passed else '⚠️  REVIEW NEEDED'}

Next Steps:
  1. Run model training (4_linear_regression_model.py)
  2. Train linear regression model
  3. Make predictions on test set
  4. Evaluate model performance
  5. Visualize results
""")

print("="*80)
print("TRAIN-TEST SPLIT COMPLETED SUCCESSFULLY!")
print("="*80)