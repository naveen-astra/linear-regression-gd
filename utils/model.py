"""
Linear Regression Model with Gradient Descent implementation from scratch.
"""

import numpy as np


class LinearRegressionGD:
    """
    Linear Regression using Gradient Descent.
    
    This implementation trains a linear regression model using gradient descent
    optimization without relying on sklearn for the training process.
    
    Parameters:
    -----------
    learning_rate : float, default=0.01
        Learning rate for gradient descent
    epochs : int, default=1000
        Number of training iterations
    alpha : float, default=0.0
        L2 regularization parameter (Ridge regression)
    """
    
    def __init__(self, learning_rate=0.01, epochs=1000, alpha=0.0):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.alpha = alpha
        self.weights = None
        self.intercept = None
        self.cost_history = []
    
    def fit(self, X, y):
        """
        Train the linear regression model using gradient descent.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values
        
        Returns:
        --------
        self : object
            Returns self for method chaining
        """
        # Initialize parameters
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.intercept = 0
        self.cost_history = []
        
        # Gradient descent
        for epoch in range(self.epochs):
            # Predictions
            y_pred = np.dot(X, self.weights) + self.intercept
            
            # Compute gradients
            dw = (-2 / n_samples) * np.dot(X.T, (y - y_pred)) + 2 * self.alpha * self.weights
            db = (-2 / n_samples) * np.sum(y - y_pred)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.intercept -= self.learning_rate * db
            
            # Compute cost (MSE with L2 regularization)
            cost = np.mean((y - y_pred) ** 2) + self.alpha * np.sum(self.weights ** 2)
            self.cost_history.append(cost)
        
        return self
    
    def predict(self, X):
        """
        Make predictions using the trained model.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
        
        Returns:
        --------
        y_pred : array, shape (n_samples,)
            Predicted values
        """
        if self.weights is None:
            raise ValueError("Model must be trained before making predictions. Call fit() first.")
        
        return np.dot(X, self.weights) + self.intercept
    
    def compute_cost(self, X, y):
        """
        Compute the cost function value.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
        y : array-like, shape (n_samples,)
            True values
        
        Returns:
        --------
        cost : float
            Cost function value (MSE with regularization)
        """
        y_pred = self.predict(X)
        cost = np.mean((y - y_pred) ** 2) + self.alpha * np.sum(self.weights ** 2)
        return cost
    
    def get_params(self):
        """
        Get model parameters.
        
        Returns:
        --------
        dict
            Dictionary containing weights and intercept
        """
        return {
            'weights': self.weights,
            'intercept': self.intercept,
            'learning_rate': self.learning_rate,
            'epochs': self.epochs,
            'alpha': self.alpha
        }
    
    def score(self, X, y):
        """
        Calculate R² score.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
        y : array-like, shape (n_samples,)
            True values
        
        Returns:
        --------
        r2 : float
            R² score
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        return r2


def compute_metrics(y_true, y_pred):
    """
    Compute various regression metrics.
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    
    Returns:
    --------
    dict
        Dictionary containing MSE, RMSE, MAE, and R² score
    """
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }
