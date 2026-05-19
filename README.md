# Apple Stock Price Prediction

## Project Overview
This project focuses on predicting Apple Inc. stock prices using Machine Learning and Deep Learning techniques. The project includes:

- Exploratory Data Analysis (EDA)
- Data preprocessing
- Feature engineering
- Time series analysis
- Model building and evaluation
- LSTM-based stock price prediction
- Deployment-ready prediction application

The dataset used in this project contains historical stock market data of Apple Inc. (AAPL).

---

## Project Structure

```

Project-1 APPLE STOCK PRICE PREDICTION/
│
├── 1_EDA.ipynb
├── 2_Model building & evaluation.ipynb
├── Python file(EDA,Model building & Evaluation).ipynb
├── AAPL.csv
├── AAPL_PPT.pptx
├── PPT_Video.mp4
├── Requirement document.docx
│
└── Apple-Stock-App/
    ├── Apple_deploy.py
    ├── lstm_model.h5
    ├── scaler.pkl
    └── last_60.npy

```

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras
- Statsmodels
- XGBoost

---

## Features

### Exploratory Data Analysis (EDA)
- Data cleaning
- Missing value checking
- Duplicate value checking
- Date formatting
- Visualization of stock trends
- Moving averages analysis
- Distribution analysis

### Model Building
- Data preprocessing
- Feature scaling
- Train-test split
- LSTM Deep Learning model
- Performance evaluation
- Future stock price prediction

### Deployment
- Deployment-ready Python application
- Saved trained model (.h5)
- Saved scaler object (.pkl)

---

## Dataset Information

Dataset: Apple Inc. Historical Stock Data (AAPL)

Main Columns:
- Date
- Open
- High
- Low
- Close
- Adj Close
- Volume

---

## How to Run the Project

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run Jupyter Notebook

```bash
jupyter notebook
```

Open and execute:
- 1_EDA.ipynb
- 2_Model building & evaluation.ipynb

### Step 3: Run Deployment File

```bash
python Apple_deploy.py
```

---

## Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Engineering
5. Data Scaling
6. Model Training
7. Model Evaluation
8. Prediction
9. Deployment

---

## Future Improvements

- Real-time stock prediction
- Streamlit or Flask web app
- Integration with live stock APIs
- Improved model optimization
- Multi-stock prediction support

---

## Author

Developed as a Machine Learning and Deep Learning project for stock market prediction using Apple stock data.
