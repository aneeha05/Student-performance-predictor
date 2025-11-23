"""
Student Performance Prediction - Step 1: Data Exploration & Cleaning
Author: Educational Analytics Team
Purpose: Load, explore, clean, and visualize student performance dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("="*80)
print("STUDENT PERFORMANCE PREDICTION - DATA EXPLORATION")
print("="*80)

# Load the dataset (update filename as needed)
df = pd.read_csv('StudentPerformanceFactors.csv')

print("\n1. Dataset Overview")
print("-" * 80)
print(f"Total Records: {len(df)}")
print(f"Total Features: {len(df.columns)}")
print(f"Dataset Shape: {df.shape}")

# ============================================================================
# 2. BASIC DATA STRUCTURE
# ============================================================================
print("\n2. First Few Records")
print("-" * 80)
print(df.head(10))

print("\n3. Dataset Information")
print("-" * 80)
print(df.info())

print("\n4. Column Names and Types")
print("-" * 80)
for col in df.columns:
    print(f"{col:35s} - {df[col].dtype}")

print("\n5. Statistical Summary")
print("-" * 80)
print(df.describe())

# ============================================================================
# 3. MISSING VALUES ANALYSIS
# ============================================================================
print("\n6. Missing Values Analysis")
print("-" * 80)

missing_data = pd.DataFrame({
    'Column': df.columns,
    'Missing_Count': df.isnull().sum(),
    'Missing_Percentage': (df.isnull().sum() / len(df)) * 100
})
missing_data = missing_data[missing_data['Missing_Count'] > 0].sort_values(
    'Missing_Percentage', ascending=False
)

if len(missing_data) > 0:
    print("Columns with Missing Values:")
    print(missing_data.to_string(index=False))
    
    # Visualize missing values
    plt.figure(figsize=(10, 6))
    plt.bar(missing_data['Column'], missing_data['Missing_Percentage'], color='coral')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Missing Percentage (%)')
    plt.title('Missing Values by Feature', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('visualizations/1_missing_values.png', dpi=300, bbox_inches='tight')
    print("\n✓ Missing value plot saved")
else:
    print("✓ No missing values found!")

# ============================================================================
# 4. DATA CLEANING
# ============================================================================
print("\n7. Data Cleaning")
print("-" * 80)

# Create a cleaned copy
df_clean = df.copy()

# Remove duplicates
duplicates = df_clean.duplicated().sum()
if duplicates > 0:
    print(f"Found {duplicates} duplicate rows - removing...")
    df_clean = df_clean.drop_duplicates()
    print(f"✓ Duplicates removed. New shape: {df_clean.shape}")
else:
    print("✓ No duplicates found")

# Handle missing values
if len(missing_data) > 0:
    print("\nHandling missing values...")
    
    # For numerical columns: fill with median
    numerical_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            print(f"  • {col}: Filled with median ({median_val:.2f})")
    
    # For categorical columns: fill with mode
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            mode_val = df_clean[col].mode()[0]
            df_clean[col].fillna(mode_val, inplace=True)
            print(f"  • {col}: Filled with mode ({mode_val})")
    
    print(f"\n✓ All missing values handled")

# Check for outliers using IQR method
print("\n8. Outlier Detection")
print("-" * 80)

numerical_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
outlier_summary = []

for col in numerical_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df_clean[(df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)]
    outlier_count = len(outliers)
    outlier_pct = (outlier_count / len(df_clean)) * 100
    
    if outlier_count > 0:
        outlier_summary.append({
            'Column': col,
            'Outliers': outlier_count,
            'Percentage': outlier_pct
        })

if outlier_summary:
    outlier_df = pd.DataFrame(outlier_summary).sort_values('Percentage', ascending=False)
    print("Outliers detected:")
    print(outlier_df.to_string(index=False))
else:
    print("✓ No significant outliers detected")

# ============================================================================
# 5. TARGET VARIABLE ANALYSIS (Exam_Score)
# ============================================================================
print("\n9. Target Variable Analysis")
print("-" * 80)

# Identify target column (common variations)
target_col = None
for col in ['Exam_Score', 'ExamScore', 'Exam Score', 'Final_Score', 'Score']:
    if col in df_clean.columns:
        target_col = col
        break

if target_col:
    print(f"Target Variable: {target_col}")
    print(f"\nStatistics:")
    print(df_clean[target_col].describe())
    
    # Visualize target distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(df_clean[target_col], bins=30, edgecolor='black', color='steelblue', alpha=0.7)
    axes[0].set_xlabel(target_col)
    axes[0].set_ylabel('Frequency')
    axes[0].set_title(f'{target_col} Distribution', fontsize=14, fontweight='bold')
    axes[0].axvline(df_clean[target_col].mean(), color='red', linestyle='--', 
                    linewidth=2, label=f'Mean: {df_clean[target_col].mean():.2f}')
    axes[0].legend()
    
    # Box plot
    axes[1].boxplot(df_clean[target_col], vert=True, patch_artist=True,
                   boxprops=dict(facecolor='lightblue', alpha=0.7))
    axes[1].set_ylabel(target_col)
    axes[1].set_title(f'{target_col} Box Plot', fontsize=14, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('visualizations/2_target_distribution.png', dpi=300, bbox_inches='tight')
    print("\n✓ Target distribution plot saved")
else:
    print("⚠️  Warning: Target column not found. Using 'Exam_Score' as default.")
    target_col = 'Exam_Score'

# ============================================================================
# 6. STUDY HOURS ANALYSIS (Primary Predictor)
# ============================================================================
print("\n10. Study Hours Analysis")
print("-" * 80)

# Identify study hours column
study_col = None
for col in ['Hours_Studied', 'Study_Hours', 'StudyHours', 'Hours Studied', 'Study Hours']:
    if col in df_clean.columns:
        study_col = col
        break

if study_col:
    print(f"Study Hours Variable: {study_col}")
    print(f"\nStatistics:")
    print(df_clean[study_col].describe())
    
    # Scatter plot: Study Hours vs Exam Score
    plt.figure(figsize=(10, 6))
    plt.scatter(df_clean[study_col], df_clean[target_col], alpha=0.5, color='teal')
    plt.xlabel(f'{study_col}', fontsize=12)
    plt.ylabel(f'{target_col}', fontsize=12)
    plt.title(f'Relationship: {study_col} vs {target_col}', fontsize=14, fontweight='bold')
    
    # Add trend line
    z = np.polyfit(df_clean[study_col], df_clean[target_col], 1)
    p = np.poly1d(z)
    plt.plot(df_clean[study_col], p(df_clean[study_col]), "r--", alpha=0.8, linewidth=2,
            label=f'Trend Line: y={z[0]:.2f}x+{z[1]:.2f}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('visualizations/3_study_hours_vs_score.png', dpi=300, bbox_inches='tight')
    print("\n✓ Study hours vs score plot saved")
    
    # Calculate correlation
    correlation = df_clean[study_col].corr(df_clean[target_col])
    print(f"\nCorrelation between {study_col} and {target_col}: {correlation:.4f}")
else:
    print("⚠️  Warning: Study hours column not found")
    study_col = 'Hours_Studied'

# ============================================================================
# 7. NUMERICAL FEATURES ANALYSIS
# ============================================================================
print("\n11. Numerical Features Distribution")
print("-" * 80)

numerical_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
print(f"Numerical Features ({len(numerical_cols)}): {numerical_cols}")

if len(numerical_cols) > 0:
    # Create distribution plots
    n_cols = min(len(numerical_cols), 9)
    n_rows = (n_cols + 2) // 3
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, n_rows * 4))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
    
    for idx, col in enumerate(numerical_cols[:9]):
        axes[idx].hist(df_clean[col], bins=30, edgecolor='black', alpha=0.7, color='skyblue')
        axes[idx].set_title(f'{col}', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Frequency')
    
    # Hide empty subplots
    for idx in range(len(numerical_cols[:9]), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('visualizations/4_numerical_distributions.png', dpi=300, bbox_inches='tight')
    print("✓ Numerical distributions saved")

# ============================================================================
# 8. CATEGORICAL FEATURES ANALYSIS
# ============================================================================
print("\n12. Categorical Features Analysis")
print("-" * 80)

categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
print(f"Categorical Features ({len(categorical_cols)}): {categorical_cols}")

if len(categorical_cols) > 0:
    print("\nUnique Values per Categorical Column:")
    for col in categorical_cols:
        unique_count = df_clean[col].nunique()
        print(f"  {col:30s}: {unique_count} unique values")
        if unique_count <= 10:
            print(f"    Values: {df_clean[col].value_counts().to_dict()}")
    
    # Visualize categorical distributions
    if len(categorical_cols) > 0:
        n_cat = min(len(categorical_cols), 6)
        n_rows = (n_cat + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, figsize=(14, n_rows * 4))
        axes = axes.flatten() if n_cat > 1 else [axes]
        
        for idx, col in enumerate(categorical_cols[:6]):
            value_counts = df_clean[col].value_counts().head(10)
            axes[idx].bar(range(len(value_counts)), value_counts.values, color='coral', alpha=0.7)
            axes[idx].set_xticks(range(len(value_counts)))
            axes[idx].set_xticklabels(value_counts.index, rotation=45, ha='right')
            axes[idx].set_title(f'{col} Distribution', fontsize=11, fontweight='bold')
            axes[idx].set_ylabel('Count')
        
        # Hide empty subplots
        for idx in range(len(categorical_cols[:6]), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('visualizations/5_categorical_distributions.png', dpi=300, bbox_inches='tight')
        print("\n✓ Categorical distributions saved")

# ============================================================================
# 9. CORRELATION ANALYSIS
# ============================================================================
print("\n13. Correlation Analysis")
print("-" * 80)

if len(numerical_cols) > 1:
    correlation_matrix = df_clean[numerical_cols].corr()
    
    # Full correlation heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Matrix - All Numerical Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('visualizations/6_correlation_matrix.png', dpi=300, bbox_inches='tight')
    print("✓ Correlation matrix saved")
    
    # Correlation with target variable
    if target_col in correlation_matrix.columns:
        target_corr = correlation_matrix[target_col].sort_values(ascending=False)
        print(f"\nCorrelation with {target_col}:")
        print(target_corr)
        
        # Visualize top correlations
        plt.figure(figsize=(10, 6))
        target_corr_plot = target_corr.drop(target_col)  # Remove self-correlation
        colors = ['green' if x > 0 else 'red' for x in target_corr_plot]
        plt.barh(range(len(target_corr_plot)), target_corr_plot.values, color=colors, alpha=0.7)
        plt.yticks(range(len(target_corr_plot)), target_corr_plot.index)
        plt.xlabel('Correlation Coefficient')
        plt.title(f'Feature Correlation with {target_col}', fontsize=14, fontweight='bold')
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('visualizations/7_target_correlations.png', dpi=300, bbox_inches='tight')
        print("✓ Target correlations plot saved")

# ============================================================================
# 10. FEATURE RELATIONSHIPS (Pairplot for key features)
# ============================================================================
print("\n14. Feature Relationships Visualization")
print("-" * 80)

# Select key features for pairplot (to avoid cluttering)
key_features = []
if study_col and study_col in df_clean.columns:
    key_features.append(study_col)
if target_col in df_clean.columns:
    key_features.append(target_col)

# Add other highly correlated features
if target_col in correlation_matrix.columns:
    top_features = correlation_matrix[target_col].abs().sort_values(ascending=False)[1:4].index.tolist()
    key_features.extend([f for f in top_features if f not in key_features])

if len(key_features) >= 3:
    print(f"Creating pairplot for features: {key_features}")
    pairplot = sns.pairplot(df_clean[key_features], diag_kind='kde', corner=True)
    pairplot.fig.suptitle('Feature Relationships (Key Variables)', y=1.02, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('visualizations/8_pairplot.png', dpi=300, bbox_inches='tight')
    print("✓ Pairplot saved")

# ============================================================================
# 11. SAVE CLEANED DATA
# ============================================================================
print("\n15. Saving Cleaned Data")
print("-" * 80)

df_clean.to_csv('data/student_data_clean.csv', index=False)
print("✓ Saved: data/student_data_clean.csv")

# Save data summary
data_summary = {
    'original_rows': len(df),
    'clean_rows': len(df_clean),
    'duplicates_removed': duplicates,
    'total_features': len(df_clean.columns),
    'numerical_features': len(numerical_cols),
    'categorical_features': len(categorical_cols),
    'target_column': target_col,
    'study_hours_column': study_col,
    'correlation_with_target': correlation if study_col else None
}

import json
with open('data/data_summary.json', 'w') as f:
    json.dump(data_summary, f, indent=4)
print("✓ Saved: data/data_summary.json")

# ============================================================================
# 12. SUMMARY REPORT
# ============================================================================
print("\n" + "="*80)
print("DATA EXPLORATION SUMMARY")
print("="*80)

print(f"""
Dataset Information:
  • Original Records: {len(df)}
  • Clean Records: {len(df_clean)}
  • Duplicates Removed: {duplicates}
  • Total Features: {len(df_clean.columns)}
  • Numerical Features: {len(numerical_cols)}
  • Categorical Features: {len(categorical_cols)}
  
Target Variable:
  • Column: {target_col}
  • Mean Score: {df_clean[target_col].mean():.2f}
  • Std Dev: {df_clean[target_col].std():.2f}
  • Range: {df_clean[target_col].min():.2f} - {df_clean[target_col].max():.2f}

Primary Predictor:
  • Column: {study_col if study_col else 'Not found'}
  • Correlation with Target: {correlation:.4f if study_col else 'N/A'}

Data Quality:
  • Missing Values: {'Handled' if len(missing_data) > 0 else 'None'}
  • Outliers: {'Detected' if outlier_summary else 'None significant'}
  • Data Cleaned: Yes

Visualizations Created:
  ✓ Missing values chart
  ✓ Target distribution (histogram & boxplot)
  ✓ Study hours vs score scatter plot
  ✓ Numerical distributions
  ✓ Categorical distributions
  ✓ Correlation matrix
  ✓ Target correlations
  ✓ Feature pairplot

Next Steps:
  1. Run preprocessing script (2_data_preprocessing.py)
  2. Split data into train/test sets
  3. Build linear regression model
  4. Evaluate predictions
""")

print("="*80)
print("DATA EXPLORATION COMPLETED SUCCESSFULLY!")
print("="*80)

# Create directories if they don't exist
import os
os.makedirs('data', exist_ok=True)
os.makedirs('visualizations', exist_ok=True)
os.makedirs('models', exist_ok=True)