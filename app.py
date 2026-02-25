import os
import pickle
import pandas as pd
from flask import Flask, render_template, request, jsonify

# Initialize Flask app
app = Flask(__name__)

# Load trained model
model = pickle.load(open('model/model.pkl', 'rb'))

# Load feature importance
feature_importance = pd.read_csv('model/feature_importance.csv')

# ===============================
# HOME ROUTE
# ===============================
@app.route('/')
def home():
    return render_template('index.html')

# ===============================
# PREDICTION ROUTE
# ===============================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        age = int(request.form['age'])
        gender = int(request.form['gender'])
        scholarship = int(request.form['scholarship'])
        hipertension = int(request.form['hipertension'])
        diabetes = int(request.form['diabetes'])
        alcoholism = int(request.form['alcoholism'])
        handcap = int(request.form['handcap'])
        sms_received = int(request.form['sms_received'])
        waiting_time = int(request.form['waiting_time'])
        neighbourhood = int(request.form['neighbourhood'])

        # Create dataframe for prediction
        input_data = pd.DataFrame([[gender, age, neighbourhood,
                                    scholarship, hipertension,
                                    diabetes, alcoholism,
                                    handcap, sms_received,
                                    waiting_time]],
                                  columns=['Gender', 'Age', 'Neighbourhood',
                                           'Scholarship', 'Hipertension',
                                           'Diabetes', 'Alcoholism',
                                           'Handcap', 'SMS_received',
                                           'Waiting_Time'])

        # Prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        # Risk logic
        if probability > 0.7:
            risk = "High Risk of No-Show"
        elif probability > 0.4:
            risk = "Medium Risk"
        else:
            risk = "Low Risk"

        result = "No-Show" if prediction == 1 else "Will Attend"

        return render_template('prediction.html',
                               prediction=result,
                               probability=round(probability * 100, 2),
                               risk=risk)

    except Exception as e:
        return str(e)

# ===============================
# DASHBOARD ROUTE
# ===============================
@app.route('/dashboard')
def dashboard():
    # Feature importance
    feature_names = feature_importance['Feature'].tolist()
    importance_values = feature_importance['Importance'].tolist()

    # Load confusion matrix
    import numpy as np
    cm = np.load("model/confusion_matrix.npy")
    cm_list = cm.tolist()

    # Load full dataset for analytics
    df = pd.read_csv("data/healthcare_appointments.csv")

    attendance_counts = df["No-show"].value_counts()
    attendance_labels = attendance_counts.index.tolist()
    attendance_values = attendance_counts.values.tolist()

    total_records = len(df)
    avg_age = round(df["Age"].mean(), 2)

    return render_template(
        "dashboard.html",
        feature_names=feature_names,
        importance_values=importance_values,
        cm=cm_list,
        attendance_labels=attendance_labels,
        attendance_values=attendance_values,
        total_records=total_records,
        avg_age=avg_age
    )

# ===============================
# MODEL COMPARISON ROUTE
# ===============================
@app.route('/comparison')
def comparison():
    comparison_df = pd.read_csv("model/model_comparison.csv")

    model_names = comparison_df["Model"].tolist()
    accuracies = comparison_df["Accuracy"].tolist()

    return render_template(
        "comparison.html",
        model_names=model_names,
        accuracies=accuracies
    )

# ===============================
# RUN APP
# ===============================
if __name__ == '__main__':
    app.run(debug=True)