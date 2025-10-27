# 📈 Linear Regression with Gradient Descent - Web App

A modern, interactive web application for training and visualizing **Linear Regression models** using **Gradient Descent** implemented from scratch (without using sklearn for training).

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29.0-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 🎯 Features

### Core Functionality
- ✅ **Manual Gradient Descent Implementation** - No sklearn for training
- ✅ **Interactive Hyperparameter Tuning** - Learning rate, epochs, regularization
- ✅ **Data Upload & Visualization** - Upload CSV or use sample data
- ✅ **Real-time Training** - Watch cost decrease over iterations
- ✅ **Model Comparison** - Compare with sklearn's LinearRegression
- ✅ **Comprehensive Metrics** - MSE, RMSE, R² score, and more
- ✅ **Beautiful Visualizations** - Interactive Plotly charts
- ✅ **Export Results** - Download predictions and model summary

### UI Highlights
- 🎨 Modern, clean interface with gradient themes
- 📊 Interactive plots (regression line, cost convergence, residuals)
- 🎛️ Real-time sliders for hyperparameter adjustment
- 📱 Responsive design (mobile-friendly)
- 💾 Download results in CSV and TXT formats

---

## 🚀 Quick Start

### Installation

1. **Clone or download this project**
   ```bash
   cd mfc3
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

4. **Open in browser**
   - The app will automatically open at `http://localhost:8501`
   - If not, manually navigate to the URL shown in terminal

---

## 📁 Project Structure

```
mfc3/
│
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
└── utils/                      # Utility modules
    ├── __init__.py
    ├── data_handler.py         # Data loading & preprocessing
    ├── model.py                # Linear Regression with GD
    └── visualizer.py           # Plotting functions
```

---

## 🎓 How It Works

### Algorithm Overview

The application implements **Linear Regression using Gradient Descent**:

1. **Initialize** weights (θ) and bias (b) to zero
2. **For each epoch**:
   - Calculate predictions: `ŷ = Xθ + b`
   - Compute gradients:
     - `∂θ = (-2/n) * X^T(y - ŷ) + 2αθ` (with L2 regularization)
     - `∂b = (-2/n) * Σ(y - ŷ)`
   - Update parameters:
     - `θ = θ - η * ∂θ`
     - `b = b - η * ∂b`
   - Calculate cost: `J = (1/n) * Σ(y - ŷ)² + α * Σθ²`
3. **Return** trained weights and bias

### Key Parameters

- **Learning Rate (η)**: Step size for gradient descent (0.0001 - 0.1)
- **Epochs**: Number of training iterations (100 - 5000)
- **Regularization (α)**: L2 penalty to prevent overfitting (0 - 1)
- **Normalization**: Feature standardization for better convergence

---

## 💡 Usage Guide

### 1. **Load Data**
   - **Option A**: Upload your own CSV file
     - First column(s): Features (X)
     - Last column: Target variable (Y)
   - **Option B**: Use built-in sample data

### 2. **Configure Hyperparameters**
   - Adjust **Learning Rate** (smaller = slower but more stable)
   - Set **Number of Epochs** (more = better convergence)
   - Tune **Regularization** (helps prevent overfitting)
   - Toggle **Normalization** (recommended for most datasets)

### 3. **Train Model**
   - Click **"Train Model"** button
   - Watch the training process
   - View real-time cost convergence

### 4. **Analyze Results**
   - **Performance Metrics**: MSE, R² score
   - **Regression Equation**: y = b + θ₁X₁ + θ₂X₂ + ...
   - **Visualizations**:
     - Regression line fit
     - Cost convergence plot
     - Residual analysis

### 5. **Compare with Sklearn**
   - Click **"Compare with Sklearn"** button
   - See side-by-side performance comparison
   - Validate your implementation

### 6. **Download Results**
   - Export predictions as CSV
   - Save model summary as TXT

---

## 📊 Example Datasets

### Sample Data Format

Your CSV should look like this:

**Simple Linear Regression (1 feature):**
```csv
X,Y
10,80
20,95
30,110
40,125
...
```

**Multiple Linear Regression (multiple features):**
```csv
X1,X2,X3,Y
5.2,3.1,1.4,10.5
4.9,2.8,1.5,9.8
6.3,3.3,1.8,12.1
...
```

---

## 🔧 Customization

### Modify Sample Data Generation
Edit `utils/data_handler.py`:
```python
def generate_sample_data(n_samples=200, n_features=1, noise=10):
    # Customize sample data parameters
    ...
```

### Change UI Theme
Edit `app.py` custom CSS section:
```python
st.markdown("""
<style>
    /* Modify colors, fonts, etc. */
</style>
""", unsafe_allow_html=True)
```

### Add New Visualizations
Extend `utils/visualizer.py`:
```python
def plot_custom_visualization(...):
    # Your custom plot
    return fig
```

---

## 🌐 Deployment

### Deploy on Streamlit Cloud

1. Push code to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Deploy!

### Deploy on Render

1. Create a `render.yaml`:
   ```yaml
   services:
     - type: web
       name: linear-regression-app
       env: python
       buildCommand: pip install -r requirements.txt
       startCommand: streamlit run app.py --server.port $PORT
   ```
2. Connect to Render and deploy

### Deploy on Railway

1. Install Railway CLI
2. Run:
   ```bash
   railway login
   railway init
   railway up
   ```

---

## 📚 Learning Resources

- **Gradient Descent**: [Andrew Ng's ML Course](https://www.coursera.org/learn/machine-learning)
- **Linear Regression**: [StatQuest Video](https://www.youtube.com/watch?v=nk2CQITm_eo)
- **Streamlit Docs**: [docs.streamlit.io](https://docs.streamlit.io)

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests
- Improve documentation

---

## 📝 License

This project is open-source and available under the MIT License.

---

## 👨‍💻 Author

Built with ❤️ for academic and educational purposes.

**Features Implemented:**
- ✅ Gradient Descent from scratch (no sklearn training)
- ✅ Interactive Streamlit UI
- ✅ Real-time visualization
- ✅ Model comparison
- ✅ Comprehensive metrics
- ✅ Data upload/download
- ✅ Deployment ready

---

## 🙏 Acknowledgments

- Streamlit team for the amazing framework
- Plotly for interactive visualizations
- scikit-learn for comparison and validation

---

## 📧 Support

If you encounter any issues or have questions:
1. Check the console for error messages
2. Ensure all dependencies are installed
3. Verify your data format matches the examples
4. Review the code documentation

---

**Happy Learning! 🎓📈**
