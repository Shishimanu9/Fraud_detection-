"""
Day 2 - File 2: LightGBM Model
===============================
LightGBM is the faster, lighter alternative to XGBoost.

Advantages over XGBoost:
- 2-3x faster training
- Lower memory usage (better for large datasets)
- Handles categorical features natively (no encoding needed)
- Better for production deployment (smaller model size)

Used by: Microsoft, Alibaba, Tencent

Expected Results: Similar to XGBoost (ROC-AUC 0.95-0.98) but faster!
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pickle
import warnings
warnings.filterwarnings('ignore')


class FraudLightGBMModel:
    """
    LightGBM model optimized for fraud detection.
    
    Faster and more memory-efficient than XGBoost.
    """
    
    def __init__(self):
        self.model = None
        self.feature_importance = None
        self.best_threshold = 0.5
        self.categorical_features = []
    
    def train(self, X_train, y_train, X_val=None, y_val=None,
              categorical_features=None, n_estimators=300, max_depth=6,
              learning_rate=0.1, early_stopping_rounds=50):
        """
        Train LightGBM model with fraud detection optimizations.
        
        Parameters:
        -----------
        X_train, y_train : Training data
        X_val, y_val : Validation data (optional)
        categorical_features : List of categorical feature names/indices
        n_estimators : Number of boosting rounds
        max_depth : Maximum tree depth
        learning_rate : Learning rate
        early_stopping_rounds : Stop if validation doesn't improve
        
        Returns:
        --------
        Trained model
        """
        
        print("=" * 70)
        print("TRAINING LIGHTGBM FRAUD DETECTION MODEL")
        print("=" * 70)
        
        # Calculate scale_pos_weight for imbalance
        n_legitimate = (y_train == 0).sum()
        n_fraud = (y_train == 1).sum()
        scale_pos_weight = n_legitimate / n_fraud
        
        print(f"\n📊 Class Imbalance Detected:")
        print(f"   Legitimate: {n_legitimate:,} ({n_legitimate/len(y_train)*100:.1f}%)")
        print(f"   Fraud: {n_fraud:,} ({n_fraud/len(y_train)*100:.1f}%)")
        print(f"   Calculated scale_pos_weight: {scale_pos_weight:.2f}")
        
        # LightGBM parameters
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'num_leaves': 2 ** max_depth - 1,
            'min_child_samples': 20,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'scale_pos_weight': scale_pos_weight,
            'verbose': -1,
            'random_state': 42,
            'n_jobs': -1
        }
        
        print(f"\n⚙️ Model Parameters:")
        for key, value in params.items():
            print(f"   {key}: {value}")
        
        # Store categorical features
        if categorical_features is not None:
            self.categorical_features = categorical_features
            print(f"\n✓ Using {len(categorical_features)} categorical features")
        
        # Prepare datasets
        train_data = lgb.Dataset(
            X_train, 
            label=y_train,
            categorical_feature=categorical_features
        )
        
        valid_sets = [train_data]
        valid_names = ['training']
        
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(
                X_val,
                label=y_val,
                categorical_feature=categorical_features,
                reference=train_data
            )
            valid_sets.append(val_data)
            valid_names.append('validation')
            print(f"✓ Using validation set for early stopping")
        
        # Train model
        print(f"\n🚀 Training LightGBM with {n_estimators} rounds...")
        
        callbacks = [
            lgb.log_evaluation(period=50),
        ]
        
        if X_val is not None:
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds))
        
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks
        )
        
        # Extract feature importance
        self.feature_importance = self.model.feature_importance(importance_type='gain')
        
        print(f"\n✅ Training Complete!")
        if X_val is not None:
            best_iteration = self.model.best_iteration
            best_score = self.model.best_score['validation']['auc']
            print(f"   Best iteration: {best_iteration}")
            print(f"   Best validation AUC: {best_score:.4f}")
        
        print("=" * 70 + "\n")
        
        return self.model
    
    def predict(self, X, threshold=None):
        """Make fraud predictions."""
        
        if self.model is None:
            raise ValueError("Model not trained! Call train() first.")
        
        if threshold is None:
            threshold = self.best_threshold
        
        probabilities = self.model.predict(X, num_iteration=self.model.best_iteration)
        predictions = (probabilities >= threshold).astype(int)
        
        return predictions
    
    def predict_proba(self, X):
        """Get fraud probability scores."""
        
        if self.model is None:
            raise ValueError("Model not trained! Call train() first.")
        
        probabilities = self.model.predict(X, num_iteration=self.model.best_iteration)
        
        return probabilities
    
    def evaluate(self, X_test, y_test, threshold=0.5):
        """Comprehensive model evaluation."""
        
        print("\n" + "=" * 70)
        print("LIGHTGBM MODEL EVALUATION")
        print("=" * 70)
        
        # Predictions
        y_pred = self.predict(X_test, threshold=threshold)
        y_pred_proba = self.predict_proba(X_test)
        
        # Classification report
        print("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
        
        # Confusion matrix
        print("\n📈 Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        print(f"\nTrue Negatives: {cm[0,0]:,}")
        print(f"False Positives: {cm[0,1]:,}")
        print(f"False Negatives: {cm[1,0]:,}")
        print(f"True Positives: {cm[1,1]:,}")
        
        # Key metrics
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        fraud_recall = cm[1,1] / (cm[1,0] + cm[1,1]) if (cm[1,0] + cm[1,1]) > 0 else 0
        fraud_precision = cm[1,1] / (cm[0,1] + cm[1,1]) if (cm[0,1] + cm[1,1]) > 0 else 0
        
        print(f"\n🎯 Key Metrics:")
        print(f"   ROC-AUC Score: {roc_auc:.4f}")
        print(f"   Fraud Recall: {fraud_recall*100:.1f}%")
        print(f"   Fraud Precision: {fraud_precision*100:.1f}%")
        
        print("=" * 70 + "\n")
        
        return {
            'roc_auc': roc_auc,
            'fraud_recall': fraud_recall,
            'fraud_precision': fraud_precision,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    def optimize_threshold(self, X_val, y_val, metric='f1'):
        """Find optimal decision threshold."""
        
        print("\n" + "=" * 70)
        print("OPTIMIZING DECISION THRESHOLD")
        print("=" * 70)
        
        y_pred_proba = self.predict_proba(X_val)
        
        thresholds = np.arange(0.1, 0.9, 0.05)
        best_score = 0
        best_threshold = 0.5
        
        print(f"\nTesting thresholds... Optimizing for: {metric.upper()}\n")
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            cm = confusion_matrix(y_val, y_pred)
            
            if cm.shape == (2, 2):
                recall = cm[1,1] / (cm[1,0] + cm[1,1]) if (cm[1,0] + cm[1,1]) > 0 else 0
                precision = cm[1,1] / (cm[0,1] + cm[1,1]) if (cm[0,1] + cm[1,1]) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                if metric == 'f1':
                    score = f1
                elif metric == 'recall':
                    score = recall
                elif metric == 'precision':
                    score = precision
                
                if score > best_score:
                    best_score = score
                    best_threshold = threshold
        
        self.best_threshold = best_threshold
        
        print(f"✅ Optimal threshold: {best_threshold:.2f}")
        print(f"   Best {metric.upper()}: {best_score:.4f}")
        print("=" * 70 + "\n")
        
        return best_threshold
    
    def get_feature_importance(self, top_n=20, feature_names=None):
        """Get and visualize feature importance."""
        
        if self.feature_importance is None:
            print("⚠️  Feature importance not available.")
            return None
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(self.feature_importance))]
        
        importance_df = pd.DataFrame({
            'feature': feature_names[:len(self.feature_importance)],
            'importance': self.feature_importance
        })
        
        importance_df = importance_df.sort_values('importance', ascending=False).head(top_n)
        
        print("\n" + "=" * 70)
        print(f"TOP {top_n} MOST IMPORTANT FEATURES")
        print("=" * 70)
        
        for idx, row in importance_df.iterrows():
            print(f"{row['feature']:<30} {row['importance']:>10.2f}")
        
        print("=" * 70 + "\n")
        
        return importance_df
    
    def save_model(self, filepath='lightgbm_fraud_model.pkl'):
        """Save trained model."""
        
        if self.model is None:
            raise ValueError("No model to save!")
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'best_threshold': self.best_threshold,
                'feature_importance': self.feature_importance,
                'categorical_features': self.categorical_features
            }, f)
        
        print(f"✅ Model saved to: {filepath}")
    
    def load_model(self, filepath='lightgbm_fraud_model.pkl'):
        """Load trained model."""
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.best_threshold = data['best_threshold']
            self.feature_importance = data['feature_importance']
            self.categorical_features = data['categorical_features']
        
        print(f"✅ Model loaded from: {filepath}")


# Example usage
if __name__ == "__main__":
    print("\n🚀 LIGHTGBM FRAUD DETECTION - DEMO\n")
    
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    X, y = make_classification(
        n_samples=10000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        weights=[0.99, 0.01],
        random_state=42
    )
    
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    print(f"Dataset created:")
    print(f"  Training: {len(X_train):,}")
    print(f"  Validation: {len(X_val):,}")
    print(f"  Test: {len(X_test):,}")
    
    # Train model
    model = FraudLightGBMModel()
    model.train(
        X_train, y_train,
        X_val, y_val,
        n_estimators=200,
        learning_rate=0.1,
        early_stopping_rounds=20
    )
    
    # Optimize threshold
    model.optimize_threshold(X_val, y_val, metric='f1')
    
    # Evaluate
    results = model.evaluate(X_test, y_test)
    
    # Feature importance
    feature_names = [f'feature_{i}' for i in range(20)]
    model.get_feature_importance(top_n=10, feature_names=feature_names)
    
    print("\n✅ LightGBM demo complete!")
    print("\n💡 ADVANTAGES:")
    print("   → 2-3x faster than XGBoost")
    print("   → Lower memory usage")
    print("   → Handles categorical features natively")
    print("   → Smaller model size for production")