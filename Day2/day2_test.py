# ===== MODIFIED IMPORTS FOR ORGANIZED FOLDER STRUCTURE =====
# Add parent directory and Day1 folder to path
import sys
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
day1_dir = os.path.join(parent_dir, 'Day1')

sys.path.append(parent_dir)
sys.path.append(day1_dir)

# Now import Day 1 modules from Day1 folder
from preprocessing import FraudDataPreprocessor
from feature_engineering import FraudFeatureEngine
from imbalance_handler import ImbalanceHandler

# Import Day 2 modules (from current directory)
from xgboost_model import FraudXGBoostModel
from lightgbm_model import FraudLightGBMModel
from isolation_forest import FraudIsolationForest
from ensemble_model import FraudEnsembleModel


def create_synthetic_fraud_dataset(n_samples=10000):
    """Create realistic synthetic fraud dataset."""
    
    print("\n" + "="*70)
    print("CREATING SYNTHETIC FRAUD DATASET")
    print("="*70)
    
    np.random.seed(42)
    
    # 99% legitimate, 1% fraud
    n_fraud = int(n_samples * 0.01)
    n_legit = n_samples - n_fraud
    
    timestamps = pd.date_range(start='2024-01-01', periods=n_samples, freq='15min')
    
    # Legitimate transactions
    legit_data = {
        'user_id': np.random.randint(1, 500, n_legit),
        'amount': np.random.exponential(50, n_legit),
        'merchant_id': np.random.randint(1, 200, n_legit),
        'timestamp': timestamps[:n_legit],
        'is_fraud': np.zeros(n_legit)
    }
    
    # Fraudulent transactions
    fraud_data = {
        'user_id': np.random.randint(1, 500, n_fraud),
        'amount': np.random.exponential(150, n_fraud),
        'merchant_id': np.random.randint(1, 200, n_fraud),
        'timestamp': timestamps[n_legit:],
        'is_fraud': np.ones(n_fraud)
    }
    
    df = pd.concat([pd.DataFrame(legit_data), pd.DataFrame(fraud_data)], ignore_index=True)
    
    # Add quality issues
    df.loc[np.random.choice(df.index, 200), 'amount'] = np.nan
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"✓ Dataset created: {len(df):,} transactions")
    print(f"  - Fraud: {(df['is_fraud']==1).sum():,} ({(df['is_fraud']==1).sum()/len(df)*100:.1f}%)")
    print("="*70)
    
    return df


def prepare_data(df):
    """Apply Day 1 preprocessing and feature engineering."""
    
    print("\n" + "="*70)
    print("APPLYING DAY 1 PREPROCESSING & FEATURE ENGINEERING")
    print("="*70)
    
    # Feature engineering
    engineer = FraudFeatureEngine()
    df_enhanced = engineer.create_all_features(
        df, user_col='user_id', amount_col='amount',
        time_col='timestamp', merchant_col='merchant_id'
    )
    
    # Preprocessing
    preprocessor = FraudDataPreprocessor()
    df_clean = preprocessor.fit_transform(df_enhanced, target_col='is_fraud')
    
    # Prepare for modeling
    y = df_clean['is_fraud']
    X = df_clean.drop(columns=['is_fraud'])
    
    # Remove datetime columns
    if 'timestamp' in X.columns:
        X = X.drop(columns=['timestamp'])
    X = X.select_dtypes(include=[np.number])
    
    print(f"\n✓ Data ready: {X.shape[1]} features")
    print("="*70)
    
    return X, y, preprocessor


def main():
    """Main test pipeline for Day 2."""
    
    print("\n" + "🚀"*35)
    print("DAY 2 COMPLETE TEST - ADVANCED MODELS")
    print("🚀"*35)
    
    # Step 1: Create and prepare data
    df = create_synthetic_fraud_dataset(n_samples=10000)
    X, y, preprocessor = prepare_data(df)
    
    # Step 2: Split data (train/val/test)
    print("\n" + "="*70)
    print("SPLITTING DATA (Train/Validation/Test)")
    print("="*70)
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"Training set: {len(X_train):,}")
    print(f"Validation set: {len(X_val):,}")
    print(f"Test set: {len(X_test):,}")
    print("="*70)
    
    # Step 3: Apply SMOTE to training data
    print("\n" + "="*70)
    print("APPLYING SMOTE TO TRAINING DATA")
    print("="*70)
    
    handler = ImbalanceHandler()
    X_train_balanced, y_train_balanced = handler.fit_resample(
        X_train, y_train, method='smotetomek'
    )
    
    # Step 4: Train XGBoost
    print("\n" + "🔹"*35)
    print("MODEL 1: XGBOOST")
    print("🔹"*35)
    
    xgb_model = FraudXGBoostModel()
    xgb_model.train(
        X_train_balanced, y_train_balanced,
        X_val, y_val,
        n_estimators=200,
        learning_rate=0.1,
        early_stopping_rounds=20
    )
    xgb_model.optimize_threshold(X_val, y_val, metric='f1')
    xgb_results = xgb_model.evaluate(X_test, y_test)
    
    # Step 5: Train LightGBM
    print("\n" + "🔹"*35)
    print("MODEL 2: LIGHTGBM")
    print("🔹"*35)
    
    lgb_model = FraudLightGBMModel()
    lgb_model.train(
        X_train_balanced, y_train_balanced,
        X_val, y_val,
        n_estimators=200,
        learning_rate=0.1,
        early_stopping_rounds=20
    )
    lgb_model.optimize_threshold(X_val, y_val, metric='f1')
    lgb_results = lgb_model.evaluate(X_test, y_test)
    
    # Step 6: Train Isolation Forest
    print("\n" + "🔹"*35)
    print("MODEL 3: ISOLATION FOREST (Anomaly Detection)")
    print("🔹"*35)
    
    # Train on legitimate transactions only
    X_train_legit = X_train_balanced[y_train_balanced == 0]
    print(f"Training on {len(X_train_legit):,} legitimate transactions")
    
    iso_model = FraudIsolationForest(contamination=0.01)
    iso_model.train(X_train_legit, n_estimators=100)
    iso_results = iso_model.evaluate(X_test, y_test)
    
    # Step 7: Train Random Forest (for ensemble comparison)
    print("\n" + "🔹"*35)
    print("MODEL 4: RANDOM FOREST (Baseline for Ensemble)")
    print("🔹"*35)
    
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train_balanced, y_train_balanced)
    
    # Step 8: Create Ensemble
    print("\n" + "🔹"*35)
    print("MODEL 5: ENSEMBLE (Combines All Models)")
    print("🔹"*35)
    
    ensemble = FraudEnsembleModel()
    ensemble.set_models(
        xgboost_model=xgb_model,
        lightgbm_model=lgb_model,
        random_forest_model=rf_model,
        isolation_forest_model=iso_model
    )
    
    # Optimize ensemble weights
    ensemble.optimize_weights(X_val, y_val)
    
    # Evaluate ensemble
    ensemble_results = ensemble.evaluate(X_test, y_test, method='hybrid')
    
    # Step 9: Compare all models
    print("\n" + "="*70)
    print("📊 FINAL COMPARISON - ALL MODELS")
    print("="*70)
    
    print(f"\n{'Model':<20} {'ROC-AUC':<12} {'Fraud Recall':<15} {'Precision':<12}")
    print("-"*70)
    
    models = {
        'XGBoost': xgb_results,
        'LightGBM': lgb_results,
        'Isolation Forest': iso_results,
        'Ensemble (Hybrid)': ensemble_results
    }
    
    for name, results in models.items():
        print(f"{name:<20} {results['roc_auc']:<12.4f} "
              f"{results['fraud_recall']*100:<15.1f} "
              f"{results['fraud_precision']*100:<12.1f}")
    
    print("="*70)
    
    # Find best model
    best_model = max(models.items(), key=lambda x: x[1]['roc_auc'])
    
    print(f"\n🏆 BEST MODEL: {best_model[0]}")
    print(f"   ROC-AUC: {best_model[1]['roc_auc']:.4f}")
    print(f"   Fraud Recall: {best_model[1]['fraud_recall']*100:.1f}%")
    
    print("\n" + "="*70)
    print("✅ DAY 2 TEST COMPLETE!")
    print("="*70)
    
    print("\n💡 KEY ACHIEVEMENTS:")
    print("   1. XGBoost: Industry-standard gradient boosting")
    print("   2. LightGBM: Faster, more efficient alternative")
    print("   3. Isolation Forest: Catches NOVEL fraud patterns")
    print("   4. Ensemble: Best overall performance")
    print(f"   5. Final ROC-AUC: {ensemble_results['roc_auc']:.4f}")
    print(f"   6. Final Fraud Recall: {ensemble_results['fraud_recall']*100:.1f}%")
    print("\n   🎯 Ready for Day 3: Explainability & Production Dashboard!")
    
    print("\n" + "🎉"*35)
    print("DAY 2 SUCCESS - Advanced Models Ready!")
    print("🎉"*35 + "\n")


if __name__ == "__main__":
    main()