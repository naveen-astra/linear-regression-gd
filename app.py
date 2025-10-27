"""
Linear Regression with Gradient Descent - Interactive Web App
A modern, interactive application for training and visualizing linear regression models.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import io
from utils.data_handler import load_data, preprocess_data, generate_sample_data
from utils.model import LinearRegressionGD
from utils.visualizer import plot_regression, plot_cost_history, plot_comparison

# Page configuration
st.set_page_config(
    page_title="Linear Regression with Gradient Descent",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        font-weight: 600;
    }
    .equation-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #1f77b4;
        font-family: 'Courier New', monospace;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'trained' not in st.session_state:
    st.session_state.trained = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'data' not in st.session_state:
    st.session_state.data = None

# Header
st.markdown('<div class="main-header">📈 Linear Regression with Gradient Descent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Train custom models with manual gradient descent implementation</div>', unsafe_allow_html=True)

# Sidebar - Configuration Panel
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Data source selection
    st.subheader("📊 Dataset")
    data_source = st.radio("Choose data source:", ["Upload CSV", "Use Sample Data"])
    
    if data_source == "Upload CSV":
        uploaded_file = st.file_uploader("Upload your CSV file", type=['csv'])
        if uploaded_file is not None:
            try:
                data = pd.read_csv(uploaded_file)
                st.session_state.data = data
                st.success(f"✅ Loaded {len(data)} rows")
            except Exception as e:
                st.error(f"Error loading file: {e}")
    else:
        st.info("Using built-in sample dataset")
        if st.button("🎲 Generate New Sample Data"):
            st.session_state.data = generate_sample_data()
            st.session_state.trained = False
        if st.session_state.data is None:
            st.session_state.data = generate_sample_data()
    
    st.divider()
    
    # Model hyperparameters
    st.subheader("🎛️ Hyperparameters")
    
    learning_rate = st.slider(
        "Learning Rate (η)",
        min_value=0.0001,
        max_value=0.1,
        value=0.01,
        step=0.0001,
        format="%.4f",
        help="Step size for gradient descent updates"
    )
    
    epochs = st.slider(
        "Number of Epochs",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100,
        help="Number of training iterations"
    )
    
    alpha = st.slider(
        "Regularization (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.01,
        help="L2 regularization parameter (0 = no regularization)"
    )
    
    normalize = st.checkbox("Normalize Features", value=True, help="Standardize features for better convergence")
    
    st.divider()
    
    # Action buttons
    col1, col2 = st.columns(2)
    with col1:
        train_button = st.button("🚀 Train Model", type="primary")
    with col2:
        reset_button = st.button("🔄 Reset")
    
    compare_button = st.button("⚖️ Compare with Sklearn")

# Reset functionality
if reset_button:
    st.session_state.trained = False
    st.session_state.model = None
    st.rerun()

# Main content area
if st.session_state.data is not None:
    data = st.session_state.data
    
    # Dataset Section
    st.header("📋 Dataset Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Samples", len(data))
    with col2:
        st.metric("Features", len(data.columns) - 1)
    with col3:
        st.metric("Target Variable", data.columns[-1])
    
    with st.expander("👁️ View Data", expanded=False):
        st.dataframe(data, use_container_width=True)
        st.write("**Statistical Summary:**")
        st.dataframe(data.describe(), use_container_width=True)
    
    # Train model
    if train_button:
        with st.spinner("🔄 Training model..."):
            try:
                # Preprocess data
                X_train, X_test, y_train, y_test, scaler = preprocess_data(
                    data, 
                    normalize=normalize
                )
                
                # Train model
                model = LinearRegressionGD(
                    learning_rate=learning_rate,
                    epochs=epochs,
                    alpha=alpha
                )
                model.fit(X_train, y_train)
                
                # Store in session state
                st.session_state.model = model
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.scaler = scaler
                st.session_state.trained = True
                st.session_state.normalize = normalize
                
                st.success("✅ Model trained successfully!")
            except Exception as e:
                st.error(f"❌ Training error: {e}")
    
    # Display results if model is trained
    if st.session_state.trained and st.session_state.model is not None:
        model = st.session_state.model
        X_train = st.session_state.X_train
        X_test = st.session_state.X_test
        y_train = st.session_state.y_train
        y_test = st.session_state.y_test
        
        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_mse = np.mean((y_train - y_train_pred) ** 2)
        test_mse = np.mean((y_test - y_test_pred) ** 2)
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        st.divider()
        
        # Model Performance Section
        st.header("📊 Model Performance")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Train MSE", f"{train_mse:.4f}")
        with col2:
            st.metric("Test MSE", f"{test_mse:.4f}")
        with col3:
            st.metric("Train R²", f"{train_r2:.4f}")
        with col4:
            st.metric("Test R²", f"{test_r2:.4f}")
        
        # Regression Equation
        st.subheader("📐 Regression Equation")
        equation = f"y = {model.intercept:.4f}"
        for i, coef in enumerate(model.weights):
            equation += f" + ({coef:.4f}) × X{i+1}"
        st.markdown(f'<div class="equation-box">{equation}</div>', unsafe_allow_html=True)
        
        st.divider()
        
        # Visualization Section
        st.header("📈 Visualizations")
        
        tab1, tab2, tab3 = st.tabs(["Regression Plot", "Cost Convergence", "Residuals"])
        
        with tab1:
            st.subheader("Regression Line Fit")
            if X_train.shape[1] == 1:
                fig = plot_regression(X_train, y_train, X_test, y_test, model)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("📊 Showing predictions vs actual values for multi-feature regression")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=y_train, y=y_train_pred,
                    mode='markers',
                    name='Train',
                    marker=dict(color='#1f77b4', size=8, opacity=0.6)
                ))
                fig.add_trace(go.Scatter(
                    x=y_test, y=y_test_pred,
                    mode='markers',
                    name='Test',
                    marker=dict(color='#ff7f0e', size=8, opacity=0.6)
                ))
                fig.add_trace(go.Scatter(
                    x=[y_train.min(), y_train.max()],
                    y=[y_train.min(), y_train.max()],
                    mode='lines',
                    name='Perfect Fit',
                    line=dict(color='red', dash='dash')
                ))
                fig.update_layout(
                    title="Predicted vs Actual Values",
                    xaxis_title="Actual Values",
                    yaxis_title="Predicted Values",
                    hovermode='closest'
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.subheader("Cost Function Convergence")
            fig = plot_cost_history(model.cost_history)
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Initial Cost", f"{model.cost_history[0]:.4f}")
            with col2:
                st.metric("Final Cost", f"{model.cost_history[-1]:.4f}")
        
        with tab3:
            st.subheader("Residual Analysis")
            residuals_train = y_train - y_train_pred
            residuals_test = y_test - y_test_pred
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=y_train_pred, y=residuals_train,
                mode='markers',
                name='Train Residuals',
                marker=dict(color='#1f77b4', size=6, opacity=0.6)
            ))
            fig.add_trace(go.Scatter(
                x=y_test_pred, y=residuals_test,
                mode='markers',
                name='Test Residuals',
                marker=dict(color='#ff7f0e', size=6, opacity=0.6)
            ))
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            fig.update_layout(
                title="Residual Plot",
                xaxis_title="Predicted Values",
                yaxis_title="Residuals",
                hovermode='closest'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Model Summary
        with st.expander("📋 Model Summary", expanded=False):
            summary_data = {
                "Parameter": ["Learning Rate", "Epochs", "Regularization (α)", "Features", "Samples", "Normalization"],
                "Value": [
                    learning_rate,
                    epochs,
                    alpha,
                    X_train.shape[1],
                    len(data),
                    "Yes" if st.session_state.normalize else "No"
                ]
            }
            st.table(pd.DataFrame(summary_data))
        
        # Comparison with sklearn
        if compare_button:
            st.divider()
            st.header("⚖️ Comparison with Sklearn")
            
            with st.spinner("Training sklearn model..."):
                sklearn_model = LinearRegression()
                sklearn_model.fit(X_train, y_train)
                
                sklearn_train_pred = sklearn_model.predict(X_train)
                sklearn_test_pred = sklearn_model.predict(X_test)
                
                sklearn_train_r2 = r2_score(y_train, sklearn_train_pred)
                sklearn_test_r2 = r2_score(y_test, sklearn_test_pred)
                sklearn_train_mse = np.mean((y_train - sklearn_train_pred) ** 2)
                sklearn_test_mse = np.mean((y_test - sklearn_test_pred) ** 2)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Gradient Descent (Custom)")
                st.metric("Train R²", f"{train_r2:.4f}")
                st.metric("Test R²", f"{test_r2:.4f}")
                st.metric("Train MSE", f"{train_mse:.4f}")
                st.metric("Test MSE", f"{test_mse:.4f}")
            
            with col2:
                st.subheader("Sklearn LinearRegression")
                st.metric("Train R²", f"{sklearn_train_r2:.4f}")
                st.metric("Test R²", f"{sklearn_test_r2:.4f}")
                st.metric("Train MSE", f"{sklearn_train_mse:.4f}")
                st.metric("Test MSE", f"{sklearn_test_mse:.4f}")
            
            # Comparison plot
            if X_train.shape[1] == 1:
                fig = plot_comparison(X_test, y_test, model, sklearn_model)
                st.plotly_chart(fig, use_container_width=True)
        
        # Download Results
        st.divider()
        st.header("💾 Download Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Prepare predictions CSV
            results_df = pd.DataFrame({
                'Actual_Train': y_train,
                'Predicted_Train': y_train_pred
            })
            test_df = pd.DataFrame({
                'Actual_Test': y_test,
                'Predicted_Test': y_test_pred
            })
            
            csv_buffer = io.StringIO()
            results_df.to_csv(csv_buffer, index=False)
            
            st.download_button(
                label="📥 Download Predictions (CSV)",
                data=csv_buffer.getvalue(),
                file_name="predictions.csv",
                mime="text/csv"
            )
        
        with col2:
            # Prepare model summary
            summary_text = f"""
Linear Regression Model Summary
================================

Hyperparameters:
- Learning Rate: {learning_rate}
- Epochs: {epochs}
- Regularization (α): {alpha}
- Normalization: {'Yes' if st.session_state.normalize else 'No'}

Performance Metrics:
- Train MSE: {train_mse:.4f}
- Test MSE: {test_mse:.4f}
- Train R²: {train_r2:.4f}
- Test R²: {test_r2:.4f}

Model Equation:
{equation}

Weights: {model.weights}
Intercept: {model.intercept:.4f}
"""
            
            st.download_button(
                label="📥 Download Summary (TXT)",
                data=summary_text,
                file_name="model_summary.txt",
                mime="text/plain"
            )

else:
    st.info("👆 Please upload a dataset or use sample data from the sidebar to get started.")

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>Built with ❤️ using Streamlit | Linear Regression from Scratch</p>
    <p><small>This app implements gradient descent without using sklearn for training</small></p>
</div>
""", unsafe_allow_html=True)
