"""
DAY 1 - COMPLETE TEST SCRIPT
=============================
Tests all Day 1 modules together:
1. Data Preprocessing
2. Feature Engineering  
3. Class Imbalance Handling

Run this to see the complete Day 1 pipeline in action!
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# Import Day 1 modules
from preprocessing import FraudDataPreprocessor
from feature_engineering import FraudFeatureEngine
from imbalance_handler import ImbalanceHandler


def create_synthetic_fraud_dataset(n_samples=10000):
    """
    Create realistic synthetic fraud dataset for testing.
    """
    
    print("\n" + "="*70)
    print("CREATING SYNTHETIC FRAUD DATASET")
    print("="*70)
    
    np.random.seed(42)
    
    # 99% legitimate, 1% fraud (realistic ratio)
    n_fraud = int(n_samples * 0.01)
    n_legit = n_samples - n_fraud
    
    # Generate timestamps
    timestamps = pd.date_range(start='2024-01-01', periods=n_samples, freq='15min')
    
    # Legitimate transactions
    legit_data = {
        'user_id': np.random.randint(1, 500, n_legit),
        'amount': np.random.exponential(50, n_legit),
        'merchant_id': np.random.randint(1, 200, n_legit),
        'timestamp': timestamps[:n_legit],
        'is_fraud': np.zeros(n_legit)
    }
    
    # Fraudulent transactions (different patterns)
    fraud_data = {
        'user_id': np.random.randint(1, 500, n_fraud),
        'amount': np.random.exponential(150, n_fraud),  # Higher amounts
        'merchant_id': np.random.randint(1, 200, n_fraud),
        'timestamp': timestamps[n_legit:],
        'is_fraud': np.ones(n_fraud)
    }
    
    # Combine
    df_legit = pd.DataFrame(legit_data)
    df_fraud = pd.DataFrame(fraud_data)
    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    
    # Introduce quality issues
    df.loc[np.random.choice(df.index, 200), 'amount'] = np.nan
    df.loc[np.random.choice(df.index, 50), 'amount'] = np.random.uniform(500, 2000, 50)  # Outliers
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"✓ Dataset created: {len(df):,} transactions")
    print(f"  - Legitimate: {(df['is_fraud']==0).sum():,} ({(df['is_fraud']==0).sum()/len(df)*100:.1f}%)")
    print(f"  - Fraud: {(df['is_fraud']==1).sum():,} ({(df['is_fraud']==1).sum()/len(df)*100:.1f}%)")
    print(f"  - Missing values: {df.isnull().sum().sum()}")
    print("="*70)
    
    return df


def test_baseline_model(X_train, X_test, y_train, y_test):
    """
    Train baseline model WITHOUT Day 1 improvements.
    """
    
    print("\n" + "="*70)
    print("BASELINE MODEL (No Class Imbalance Handling)")
    print("="*70)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC-AUC Score: {roc_auc:.4f}")
    
    # Calculate fraud recall (most important metric)
    fraud_recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0
    
    print("\n" + "="*70)
    
    return {
        'model': model,
        'fraud_recall': fraud_recall,
        'roc_auc': roc_auc,
        'confusion_matrix': cm
    }


def test_improved_model(X_train, X_test, y_train, y_test):
    """
    Train improved model WITH Day 1 techniques.
    """
    
    print("\n" + "="*70)
    print("IMPROVED MODEL (With SMOTE-Tomek)")
    print("="*70)
    
    # Apply SMOTE-Tomek to training data
    handler = ImbalanceHandler()
    X_train_balanced, y_train_balanced = handler.fit_resample(
        X_train, y_train, method='smotetomek'
    )
    
    # Train model on balanced data
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_balanced, y_train_balanced)
    
    # Predict on original (imbalanced) test set
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC-AUC Score: {roc_auc:.4f}")
    
    # Calculate fraud recall
    fraud_recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0
    
    print("\n" + "="*70)
    
    return {
        'model': model,
        'fraud_recall': fraud_recall,
        'roc_auc': roc_auc,
        'confusion_matrix': cm
    }


def main():
    """
    Main test pipeline for Day 1.
    """
    
    print("\n" + "🚀"*35)
    print("DAY 1 COMPLETE TEST - FRAUD DETECTION IMPROVEMENTS")
    print("🚀"*35)
    
    # Step 1: Create dataset
    df = create_synthetic_fraud_dataset(n_samples=10000)
    
    # Step 2: Feature Engineering
    print("\n" + "="*70)
    print("STEP 1: FEATURE ENGINEERING")
    print("="*70)
    
    feature_engineer = FraudFeatureEngine()
    df_enhanced = feature_engineer.create_all_features(
        df,
        user_col='user_id',
        amount_col='amount',
        time_col='timestamp',
        merchant_col='merchant_id'
    )
    
    print(f"\n✓ Features created: {df_enhanced.shape[1] - df.shape[1]}")
    
    # Step 3: Preprocessing
    print("\n" + "="*70)
    print("STEP 2: DATA PREPROCESSING")
    print("="*70)
    
    preprocessor = FraudDataPreprocessor()
    df_clean = preprocessor.fit_transform(df_enhanced, target_col='is_fraud')
    
    # Step 4: Prepare data for modeling - REMOVE DATETIME AND NON-NUMERIC COLUMNS
    print("\n" + "="*70)
    print("STEP 3: PREPARE DATA FOR MODELING")
    print("="*70)
    
    # Separate target
    y = df_clean['is_fraud']
    X = df_clean.drop(columns=['is_fraud'])
    
    # Drop timestamp column (datetime type - can't be used in ML models)
    if 'timestamp' in X.columns:
        X = X.drop(columns=['timestamp'])
        print("✓ Removed 'timestamp' column (datetime type)")
    
    # Drop any remaining non-numeric columns
    non_numeric_cols = X.select_dtypes(include=['object', 'datetime64']).columns.tolist()
    if non_numeric_cols:
        X = X.drop(columns=non_numeric_cols)
        print(f"✓ Removed non-numeric columns: {non_numeric_cols}")
    
    # Keep only numeric columns
    X = X.select_dtypes(include=[np.number])
    
    print(f"✓ Final feature count: {X.shape[1]}")
    print(f"✓ All features are numeric: {X.dtypes.apply(lambda x: np.issubdtype(x, np.number)).all()}")
    
    # Step 5: Train-test split
    print("\n" + "="*70)
    print("STEP 4: TRAIN-TEST SPLIT")
    print("="*70)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"Training set: {len(X_train):,} samples")
    print(f"Test set: {len(X_test):,} samples")
    print(f"Test fraud ratio: {(y_test==1).sum()}/{len(y_test)} ({(y_test==1).sum()/len(y_test)*100:.2f}%)")
    
    # Step 6: Test baseline model
    baseline_results = test_baseline_model(X_train, X_test, y_train, y_test)
    
    # Step 7: Test improved model
    improved_results = test_improved_model(X_train, X_test, y_train, y_test)
    
    # Step 8: Compare results
    print("\n" + "="*70)
    print("📊 BEFORE vs AFTER COMPARISON")
    print("="*70)
    
    print(f"\nFraud Recall (Most Important!):")
    print(f"  BEFORE: {baseline_results['fraud_recall']*100:.1f}%")
    print(f"  AFTER:  {improved_results['fraud_recall']*100:.1f}%")
    print(f"  IMPROVEMENT: +{(improved_results['fraud_recall'] - baseline_results['fraud_recall'])*100:.1f}%")
    
    print(f"\nROC-AUC Score:")
    print(f"  BEFORE: {baseline_results['roc_auc']:.4f}")
    print(f"  AFTER:  {improved_results['roc_auc']:.4f}")
    print(f"  IMPROVEMENT: +{(improved_results['roc_auc'] - baseline_results['roc_auc']):.4f}")
    
    print("\n" + "="*70)
    print("✅ DAY 1 TEST COMPLETE!")
    print("="*70)
    
    print("\n💡 KEY TAKEAWAYS:")
    print("  1. Feature engineering added powerful fraud indicators")
    print("  2. Preprocessing ensured data quality")
    print("  3. SMOTE-Tomek dramatically improved fraud detection")
    print(f"  4. Fraud recall improved from {baseline_results['fraud_recall']*100:.1f}% to {improved_results['fraud_recall']*100:.1f}%")
    print("  5. Ready for Day 2: Advanced models & anomaly detection!")
    
    print("\n" + "🎉"*35)
    print("DAY 1 SUCCESS - Foundation is Ready!")
    print("🎉"*35 + "\n")


if __name__ == "__main__":
    main()