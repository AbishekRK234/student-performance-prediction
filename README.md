# Student Performance Prediction System

A machine learning project that predicts student academic performance using **Logistic Regression, Decision Tree, Random Forest, and Artificial Neural Network (ANN)** models, served through a **Flask web application**.

## Project Structure

```
student-performance-prediction/
├── app.py                          # Flask web app (run this)
├── data_loader.py                  # Data loading & preprocessing
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── data/
│   ├── student-mat.csv             # Mathematics dataset
│   └── student-por.csv             # Portuguese dataset
├── models/
│   ├── __init__.py
│   ├── logistic_regression_model.py
│   ├── decision_tree_model.py
│   ├── random_forest_model.py
│   └── ann_model.py
└── templates/
    └── index.html                  # Web interface
```

## Setup Instructions

**Recommended Python Version:** 3.10 or 3.11

### Step 1: Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run the application

```bash
python app.py
```

Then open your browser to **http://127.0.0.1:5000**

## How to Use

1. **Data & Training:** View dataset info, select features and models, then click "Train All Models".
2. **Results & Comparison:** See accuracy, precision, recall, and F1-score for all models side by side, plus 5-fold cross-validation scores.
3. **Predict:** Enter a student's data and get a performance prediction with confidence probabilities from any trained model.
4. **Visualizations:** View accuracy comparison charts, confusion matrices, feature importance, and the ANN training loss curve.

## Dataset

UCI Student Performance Dataset — contains 395 Math and 649 Portuguese student records with 33 attributes covering academic, demographic, and behavioral factors.

**Target:** G3 (Final Grade, 0–20) → classified as:

* **Low:** 0–9
* **Medium:** 10–14
* **High:** 15–20

## Authors

* Aryan Anand (24WU0101036)
* Yashas Chandra (24WU0101037)
* Ayush Prakash (24WU0101041)
* Abishek R.K (24WU0101048)
* Ayush Jain (24WU0101056)
