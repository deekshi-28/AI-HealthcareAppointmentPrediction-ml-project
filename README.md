# 🏥 AI-Based Healthcare Appointment Prediction

## 📌 Project Overview

This project presents an AI-based system designed to predict whether a patient will attend or miss a scheduled medical appointment. Patient no-shows are a major challenge in healthcare systems, leading to inefficient resource utilization, increased waiting times, and financial losses.

The system uses machine learning techniques to analyze historical appointment data and classify patients into attendance or no-show categories. The final model is deployed using a Flask-based web application with an interactive analytics dashboard.

---

# 🎯 Project Objectives

* Predict patient appointment attendance using machine learning.
* Perform data preprocessing and feature engineering.
* Compare multiple ML models and select the best-performing algorithm.
* Deploy the trained model using Flask for real-time predictions.
* Provide an analytics dashboard for visualization and decision support.

---

# 🧩 Project Modules

---

## 🔹 Module 1: Healthcare Dataset Management

### Purpose

Create a reliable dataset for prediction.

### Working

* Collects historical healthcare appointment data (patient details, appointment date, attendance status).
* Stores and manages data securely.
* Handles missing values and performs basic validation.

### Outcome

Structured and clean dataset ready for preprocessing and model training.

---

## 🔹 Module 2: Data Preprocessing & Feature Engineering

### Purpose

Prepare data in ML-ready format.

### Working

* Removes duplicate records and handles null values.
* Converts categorical variables into numerical format.
* Creates engineered features such as:

  * Waiting Time
  * Day of Appointment
  * Previous no-show history

### Outcome

Improved dataset quality and enhanced predictive capability.

---

## 🔹 Module 3: Machine Learning Prediction Model

### Purpose

Serve as the core intelligence of the system.

### Working

* Trains multiple classification algorithms:

  * Logistic Regression
  * Decision Tree
  * Random Forest
* Evaluates models using accuracy and confusion matrix.
* Selects Random Forest as the final model due to superior performance.

### Outcome

Optimized predictive model capable of forecasting appointment attendance with high accuracy.

---

## 🔹 Module 4: Prediction & Scheduling Optimization

### Purpose

Provide practical healthcare optimization support.

### Working

* Predicts future appointment outcomes.
* Calculates no-show probability.
* Classifies patients into risk levels (Low / Medium / High).
* Assists hospitals in:

  * Overbooking decisions
  * Optimizing doctor schedules
  * Reducing waiting time

### Outcome

Decision-support tool for appointment management.

---

## 🔹 Module 5: Results Visualization & Reporting

### Purpose

Enable easy understanding and data-driven decisions.

### Working

* Displays prediction results with probability scores.
* Shows feature importance graph.
* Visualizes attendance distribution using pie chart.
* Displays confusion matrix and model comparison graph.

### Outcome

Interactive analytics dashboard for healthcare administrators.

---

# ⚙️ Technologies Used

* Python
* Pandas & NumPy
* Scikit-learn
* Flask
* Bootstrap
* Chart.js

---

# 🧠 Machine Learning Model

The final model used is **Random Forest Classifier** because:

* Handles nonlinear relationships effectively
* Reduces overfitting
* Works well with mixed feature types
* Provides feature importance for interpretability

---

# 🚀 How to Run the Project

### Step 1: Install Required Libraries

```
pip install -r requirements.txt
```

### Step 2: Run the Application

```
python app.py
```

### Step 3: Open Browser

```
http://127.0.0.1:5000
```

---

# 📊 Features of the Web Application

* Real-time appointment prediction
* Probability-based risk classification
* Interactive analytics dashboard
* Model comparison visualization
* Confusion matrix display

---

## 📊 Dataset Information

This project uses the **Medical Appointment No-Show Dataset** to predict whether a patient will attend or miss a scheduled healthcare appointment.

### 📁 Dataset Name:

**Medical Appointment No Shows**

### 🔗 Source:

Kaggle – Medical Appointment No Shows Dataset
(https://www.kaggle.com/datasets/joniarroba/noshowappointments)


### 📌 Dataset Description:

The dataset contains **110,527 medical appointment records** with the following attributes:

* Patient ID
* Appointment ID
* Gender
* Age
* Scheduled Day
* Appointment Day
* Neighbourhood
* Scholarship (Government support)
* Hypertension
* Diabetes
* Alcoholism
* Handicap
* SMS Received
* No-show (Target variable)

### 🎯 Target Variable:

* **No-show = Yes** → Patient missed appointment
* **No-show = No** → Patient attended appointment

### ⚙️ Feature Engineering Performed:

* Waiting Time (Appointment Day − Scheduled Day)
* Encoding categorical variables
* Data cleaning and preprocessing

---
# 🔮 Future Enhancements

* Hyperparameter tuning for improved accuracy
* Cloud deployment
* Real-time hospital database integration
* Automated SMS reminder integration
* Advanced ML algorithms (XGBoost, Gradient Boosting)

---

# 🎓 Academic Value

This project demonstrates:

* Application of machine learning in healthcare analytics
* Integration of AI with web-based deployment
* Practical decision-support system development
* Use of engineering best practices in implementation

---

# 📌 Conclusion

The AI-Based Healthcare Appointment Prediction system successfully integrates machine learning with a real-time web application to predict patient attendance behavior. By leveraging Random Forest classification and interactive dashboard analytics, the system enhances appointment scheduling efficiency and supports healthcare decision-making.
