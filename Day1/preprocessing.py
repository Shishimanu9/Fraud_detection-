"""
Day 1 - File 3: Data Preprocessing
===================================
Smart data preprocessing ensures high-quality inputs for ML models.

This module handles:
- Missing value imputation (smart strategies for different data types)
- Outlier detection and capping (prevents model distortion)
- Feature scaling (StandardScaler for tree-based models)
- Automated data quality checks

Without proper preprocessing, even the best models fail!
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class FraudDataPreprocessor:
    """
    Comprehensive preprocessing for fraud detection data.
    
    Ensures data quality and proper formatting for ML models.
    """
    
    def __init__(self):
        self.scalers = {}
        self.imputers = {}
        self.outlier_bounds = {}
        self.feature_types = {}
    
    def fit_transform(self, df, target_col='is_fraud'):
        """
        Complete preprocessing pipeline: quality check → imputation → outlier handling → scaling.
        
        Parameters:
        -----------
        df : DataFrame
            Raw transaction data
        target_col : str
            Name of target column (will be excluded from preprocessing)
            
        Returns:
        --------
        DataFrame : Preprocessed data ready for modeling
        """
        
        print("=" * 60)
        print("DATA PREPROCESSING PIPELINE")
        print("=" * 60)
        
        df = df.copy()
        
        # Step 1: Data quality checks
        print("\n📊 Step 1: Data Quality Assessment")
        self._data_quality_check(df)
        
        # Separate features and target
        if target_col in df.columns:
            y = df[target_col]
            X = df.drop(columns=[target_col])
        else:
            y = None
            X = df
        
        # Step 2: Handle missing values
        print("\n🔧 Step 2: Missing Value Imputation")
        X = self._handle_missing_values(X)
        
        # Step 3: Outlier detection and treatment
        print("\n🎯 Step 3: Outlier Detection and Treatment")
        X = self._handle_outliers(X)
        
        # Step 4: Feature scaling
        print("\n📏 Step 4: Feature Scaling")
        X = self._scale_features(X)
        
        # Combine back with target
        if y is not None:
            result = pd.concat([X, y.reset_index(drop=True)], axis=1)
        else:
            result = X
        
        print("\n✅ Preprocessing complete!")
        print(f"   Final shape: {result.shape}")
        print("=" * 60 + "\n")
        
        return result
    
    def transform(self, df, target_col='is_fraud'):
        """
        Apply fitted preprocessing to new data (e.g., test set or production data).
        
        Uses the same imputers, scalers, and outlier bounds fitted on training data.
        """
        
        print("Applying fitted preprocessing to new data...")
        
        df = df.copy()
        
        # Separate features and target
        if target_col in df.columns:
            y = df[target_col]
            X = df.drop(columns=[target_col])
        else:
            y = None
            X = df
        
        # Apply transformations
        X = self._handle_missing_values(X, fit=False)
        X = self._handle_outliers(X, fit=False)
        X = self._scale_features(X, fit=False)
        
        # Combine back
        if y is not None:
            result = pd.concat([X, y.reset_index(drop=True)], axis=1)
        else:
            result = X
        
        return result
    
    def _data_quality_check(self, df):
        """
        Comprehensive data quality assessment.
        """
        
        n_rows, n_cols = df.shape
        
        print(f"   Dataset shape: {n_rows:,} rows × {n_cols} columns")
        
        # Missing values
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100
        
        if missing.sum() > 0:
            print(f"\n   ⚠️  Missing values detected:")
            for col in missing[missing > 0].index:
                print(f"      • {col}: {missing[col]:,} ({missing_pct[col]:.1f}%)")
        else:
            print(f"   ✓ No missing values")
        
        # Duplicates
        n_duplicates = df.duplicated().sum()
        if n_duplicates > 0:
            print(f"\n   ⚠️  Duplicate rows: {n_duplicates:,} ({n_duplicates/len(df)*100:.1f}%)")
        else:
            print(f"   ✓ No duplicate rows")
        
        # Data types
        print(f"\n   Data types:")
        print(f"      • Numeric: {df.select_dtypes(include=[np.number]).shape[1]} columns")
        print(f"      • Categorical: {df.select_dtypes(include=['object', 'category']).shape[1]} columns")
        print(f"      • Datetime: {df.select_dtypes(include=['datetime64']).shape[1]} columns")
    
    def _handle_missing_values(self, df, fit=True):
        """
        Smart missing value imputation based on data type and distribution.
        """
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        # Numeric columns: use median (robust to outliers)
        if len(numeric_cols) > 0:
            if fit:
                self.imputers['numeric'] = SimpleImputer(strategy='median')
                df[numeric_cols] = self.imputers['numeric'].fit_transform(df[numeric_cols])
                print(f"   ✓ Imputed {len(numeric_cols)} numeric columns (median strategy)")
            else:
                df[numeric_cols] = self.imputers['numeric'].transform(df[numeric_cols])
        
        # Categorical columns: use most frequent
        if len(categorical_cols) > 0:
            if fit:
                self.imputers['categorical'] = SimpleImputer(strategy='most_frequent')
                df[categorical_cols] = self.imputers['categorical'].fit_transform(df[categorical_cols])
                print(f"   ✓ Imputed {len(categorical_cols)} categorical columns (mode strategy)")
            else:
                df[categorical_cols] = self.imputers['categorical'].transform(df[categorical_cols])
        
        return df
    
    def _handle_outliers(self, df, fit=True, method='iqr', threshold=3):
        """
        Detect and cap outliers using IQR or Z-score method.
        
        Parameters:
        -----------
        method : str
            'iqr' (Interquartile Range) or 'zscore' (Standard deviations)
        threshold : float
            For IQR: multiplier (default 3 = very conservative)
            For Z-score: number of standard deviations (default 3)
        """
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outliers_capped = 0
        
        for col in numeric_cols:
            if fit:
                if method == 'iqr':
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                    
                elif method == 'zscore':
                    mean = df[col].mean()
                    std = df[col].std()
                    lower_bound = mean - threshold * std
                    upper_bound = mean + threshold * std
                
                self.outlier_bounds[col] = (lower_bound, upper_bound)
            else:
                lower_bound, upper_bound = self.outlier_bounds[col]
            
            # Cap outliers
            n_outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
            outliers_capped += n_outliers
        
        if fit:
            print(f"   ✓ Outliers detected and capped: {outliers_capped:,} values")
            print(f"      Method: {method.upper()}, Threshold: {threshold}")
        
        return df
    
    def _scale_features(self, df, fit=True, method='standard'):
        """
        Scale numeric features for model training.
        
        Parameters:
        -----------
        method : str
            'standard' (StandardScaler) or 'robust' (RobustScaler)
        """
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            print("   ⚠️  No numeric columns to scale")
            return df
        
        if fit:
            if method == 'standard':
                self.scalers['scaler'] = StandardScaler()
            elif method == 'robust':
                self.scalers['scaler'] = RobustScaler()
            
            df[numeric_cols] = self.scalers['scaler'].fit_transform(df[numeric_cols])
            print(f"   ✓ Scaled {len(numeric_cols)} numeric features ({method} scaling)")
        else:
            df[numeric_cols] = self.scalers['scaler'].transform(df[numeric_cols])
        
        return df
    
    def remove_duplicates(self, df):
        """
        Remove duplicate rows from dataset.
        """
        
        n_before = len(df)
        df = df.drop_duplicates()
        n_removed = n_before - len(df)
        
        if n_removed > 0:
            print(f"   ✓ Removed {n_removed:,} duplicate rows ({n_removed/n_before*100:.1f}%)")
        
        return df
    
    def get_preprocessing_summary(self):
        """
        Get summary of all preprocessing steps applied.
        """
        
        summary = {
            'imputers': list(self.imputers.keys()),
            'scalers': list(self.scalers.keys()),
            'outlier_bounds_set': len(self.outlier_bounds),
        }
        
        return summary


# Example usage
if __name__ == "__main__":
    print("\n🚀 DATA PREPROCESSING - DEMO\n")
    
    # Create sample data with quality issues
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'amount': np.random.exponential(50, n_samples),
        'age': np.random.randint(18, 80, n_samples),
        'credit_score': np.random.randint(300, 850, n_samples),
        'transaction_count': np.random.poisson(10, n_samples),
        'is_fraud': np.random.choice([0, 1], n_samples, p=[0.99, 0.01])
    }
    
    df = pd.DataFrame(data)
    
    # Introduce quality issues
    # 1. Missing values
    df.loc[np.random.choice(df.index, 50), 'amount'] = np.nan
    df.loc[np.random.choice(df.index, 30), 'credit_score'] = np.nan
    
    # 2. Outliers
    df.loc[np.random.choice(df.index, 20), 'amount'] = np.random.uniform(500, 1000, 20)
    
    # 3. Duplicates
    df = pd.concat([df, df.iloc[:10]], ignore_index=True)
    
    print("Sample data with quality issues created:")
    print(f"Shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Duplicates: {df.duplicated().sum()}")
    
    # Initialize preprocessor
    preprocessor = FraudDataPreprocessor()
    
    # Apply preprocessing
    df_clean = preprocessor.fit_transform(df, target_col='is_fraud')
    
    print("\n📊 BEFORE vs AFTER:")
    print(f"   Shape: {df.shape} → {df_clean.shape}")
    print(f"   Missing values: {df.isnull().sum().sum()} → {df_clean.isnull().sum().sum()}")
    print(f"   Duplicates: {df.duplicated().sum()} → {df_clean.duplicated().sum()}")
    
    print("\n📋 Sample of preprocessed data:")
    print(df_clean.head())
    
    print("\n✅ Preprocessing complete!")
    print("\n💡 BENEFITS:")
    print("   → Missing values handled intelligently")
    print("   → Outliers capped to prevent model distortion")
    print("   → Features scaled for optimal model performance")
    print("   → Data quality ensured for reliable predictions")