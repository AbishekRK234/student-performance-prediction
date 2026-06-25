# Student Performance Prediction System

A machine learning project that predicts student academic performance using **Logistic Regression**, **Decision Tree**, and **Artificial Neural Network (ANN)** models, with a Tkinter GUI.

## Project Structure

```
student_project/
├── app.py                          # Main Tkinter GUI (run this)
├── data_loader.py                  # Data loading & preprocessing
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── data/
│   ├── student-mat.csv             # Mathematics dataset
│   └── student-por.csv             # Portuguese dataset
└── models/
    ├── __init__.py
    ├── logistic_regression_model.py
    ├── decision_tree_model.py
    └── ann_model.py
```

## Setup Instructions

### Recommended Python Version: **3.10 or 3.11**

Tkinter comes bundled with Python on Windows. On Linux you may need `sudo apt install python3-tk`.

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

## How to Use

1. **Data & Training tab**: View dataset info, select features and models, then click "Train All Models".
2. **Results & Comparison tab**: See accuracy, precision, recall, F1-score for all models side by side.
3. **Predict tab**: Enter a student's data and get a performance prediction from any trained model.
4. **Visualizations tab**: View accuracy bar charts, confusion matrices, feature importance, ANN loss curve, and grouped metric comparisons.

## Dataset

UCI Student Performance Dataset — contains 395 Math and 649 Portuguese student records with 33 attributes covering academic, demographic, and behavioral factors.

**Target**: G3 (Final Grade, 0-20) → classified as:
- **Low**: 0–9
- **Medium**: 10–14
- **High**: 15–20

## Authors

- Aryan Anand (24WU0101036)
- Yashas Chandra (24WU0101037)
- Ayush Prakash (24WU0101041)
- Abishek R.K (24WU0101048)
- Ayush Jain (24WU0101056)
