"""
Visualization utilities for plotting regression results.
"""

import plotly.graph_objects as go
import plotly.express as px
import numpy as np


def plot_regression(X_train, y_train, X_test, y_test, model):
    """
    Plot regression line with training and test data (for single feature).
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training targets
    X_test : array-like
        Test features
    y_test : array-like
        Test targets
    model : LinearRegressionGD
        Trained model
    
    Returns:
    --------
    fig : plotly.graph_objects.Figure
        Plotly figure object
    """
    fig = go.Figure()
    
    # Training data
    fig.add_trace(go.Scatter(
        x=X_train.flatten(),
        y=y_train,
        mode='markers',
        name='Training Data',
        marker=dict(color='#1f77b4', size=8, opacity=0.6)
    ))
    
    # Test data
    fig.add_trace(go.Scatter(
        x=X_test.flatten(),
        y=y_test,
        mode='markers',
        name='Test Data',
        marker=dict(color='#ff7f0e', size=8, opacity=0.6)
    ))
    
    # Regression line
    X_range = np.linspace(X_train.min(), X_train.max(), 100).reshape(-1, 1)
    y_pred = model.predict(X_range)
    
    fig.add_trace(go.Scatter(
        x=X_range.flatten(),
        y=y_pred,
        mode='lines',
        name='Regression Line',
        line=dict(color='red', width=3)
    ))
    
    fig.update_layout(
        title='Linear Regression: Data and Fitted Line',
        xaxis_title='Feature (X)',
        yaxis_title='Target (Y)',
        hovermode='closest',
        template='plotly_white',
        height=500
    )
    
    return fig


def plot_cost_history(cost_history):
    """
    Plot cost function convergence over epochs.
    
    Parameters:
    -----------
    cost_history : list
        List of cost values at each epoch
    
    Returns:
    --------
    fig : plotly.graph_objects.Figure
        Plotly figure object
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=list(range(len(cost_history))),
        y=cost_history,
        mode='lines',
        name='Cost',
        line=dict(color='#2ca02c', width=2),
        fill='tozeroy',
        fillcolor='rgba(44, 160, 44, 0.2)'
    ))
    
    fig.update_layout(
        title='Cost Function Convergence',
        xaxis_title='Epoch',
        yaxis_title='Cost (MSE)',
        hovermode='x',
        template='plotly_white',
        height=400
    )
    
    return fig


def plot_comparison(X_test, y_test, custom_model, sklearn_model):
    """
    Compare predictions from custom gradient descent and sklearn models.
    
    Parameters:
    -----------
    X_test : array-like
        Test features
    y_test : array-like
        True test values
    custom_model : LinearRegressionGD
        Custom gradient descent model
    sklearn_model : sklearn.linear_model.LinearRegression
        Sklearn linear regression model
    
    Returns:
    --------
    fig : plotly.graph_objects.Figure
        Plotly figure object
    """
    fig = go.Figure()
    
    # Test data
    fig.add_trace(go.Scatter(
        x=X_test.flatten(),
        y=y_test,
        mode='markers',
        name='Actual Data',
        marker=dict(color='gray', size=8, opacity=0.5)
    ))
    
    # Custom model predictions
    X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1, 1)
    y_custom = custom_model.predict(X_range)
    
    fig.add_trace(go.Scatter(
        x=X_range.flatten(),
        y=y_custom,
        mode='lines',
        name='Gradient Descent (Custom)',
        line=dict(color='#1f77b4', width=3)
    ))
    
    # Sklearn model predictions
    y_sklearn = sklearn_model.predict(X_range)
    
    fig.add_trace(go.Scatter(
        x=X_range.flatten(),
        y=y_sklearn,
        mode='lines',
        name='Sklearn LinearRegression',
        line=dict(color='#ff7f0e', width=3, dash='dash')
    ))
    
    fig.update_layout(
        title='Model Comparison: Gradient Descent vs Sklearn',
        xaxis_title='Feature (X)',
        yaxis_title='Target (Y)',
        hovermode='closest',
        template='plotly_white',
        height=500
    )
    
    return fig


def plot_residuals(y_true, y_pred):
    """
    Plot residuals for regression diagnostics.
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    
    Returns:
    --------
    fig : plotly.graph_objects.Figure
        Plotly figure object
    """
    residuals = y_true - y_pred
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=y_pred,
        y=residuals,
        mode='markers',
        marker=dict(color='#9467bd', size=6, opacity=0.6)
    ))
    
    fig.add_hline(y=0, line_dash="dash", line_color="red", line_width=2)
    
    fig.update_layout(
        title='Residual Plot',
        xaxis_title='Predicted Values',
        yaxis_title='Residuals',
        hovermode='closest',
        template='plotly_white',
        height=400
    )
    
    return fig


def plot_feature_importance(weights, feature_names):
    """
    Plot feature importance based on model weights.
    
    Parameters:
    -----------
    weights : array-like
        Model weights
    feature_names : list
        Names of features
    
    Returns:
    --------
    fig : plotly.graph_objects.Figure
        Plotly figure object
    """
    importance = np.abs(weights)
    
    fig = go.Figure(go.Bar(
        x=importance,
        y=feature_names,
        orientation='h',
        marker=dict(
            color=importance,
            colorscale='Viridis',
            showscale=True
        )
    ))
    
    fig.update_layout(
        title='Feature Importance (Absolute Weight Values)',
        xaxis_title='Absolute Weight',
        yaxis_title='Features',
        template='plotly_white',
        height=400
    )
    
    return fig
