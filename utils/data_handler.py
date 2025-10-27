"""
Data handling utilities for loading and preprocessing datasets.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(file_path):
    """
    Load data from a CSV file.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file
    
    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    try:
        data = pd.read_csv(file_path)
        return data
    except Exception as e:
        raise ValueError(f"Error loading data: {e}")


def generate_sample_data(n_samples=200, n_features=1, noise=10, random_state=42):
    """
    Generate sample dataset for linear regression.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features
    noise : float
        Standard deviation of Gaussian noise
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    pd.DataFrame
        Generated dataset
    """
    np.random.seed(random_state)
    
    if n_features == 1:
        X = np.random.uniform(0, 100, n_samples)
        y = 3 * X + 50 + np.random.normal(0, noise, n_samples)
        
        df = pd.DataFrame({
            'X': X,
            'Y': y
        })
    else:
        X = np.random.randn(n_samples, n_features) * 10
        true_weights = np.random.randn(n_features) * 5
        y = X @ true_weights + 50 + np.random.normal(0, noise, n_samples)
        
        feature_names = [f'X{i+1}' for i in range(n_features)]
        df = pd.DataFrame(X, columns=feature_names)
        df['Y'] = y
    
    return df


def preprocess_data(data, target_col=None, test_size=0.2, normalize=True, random_state=42):
    """
    Preprocess data: split into train/test and optionally normalize.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input dataset
    target_col : str, optional
        Name of target column (if None, uses last column)
    test_size : float
        Proportion of data for testing
    normalize : bool
        Whether to standardize features
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    tuple
        X_train, X_test, y_train, y_test, scaler
    """
    if target_col is None:
        target_col = data.columns[-1]
    
    # Separate features and target
    X = data.drop(columns=[target_col]).values
    y = data[target_col].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Normalize if requested
    scaler = None
    if normalize:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler


def save_predictions(y_true, y_pred, file_path):
    """
    Save predictions to a CSV file.
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    file_path : str
        Path to save the CSV file
    """
    results = pd.DataFrame({
        'Actual': y_true,
        'Predicted': y_pred,
        'Residual': y_true - y_pred
    })
    results.to_csv(file_path, index=False)
    return results
