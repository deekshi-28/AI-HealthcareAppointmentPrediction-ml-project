import sys
import os
import pickle
import pandas as pd
import numpy as np

# Add parent directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.preprocessing import load_and_preprocess_data
from utils.model_evaluation import evaluate_model

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# ===============================
# Load and preprocess data
# ===============================
data = load_and_preprocess_data('data/healthcare_appointments.csv')

X = data.drop('No-show', axis=1)
y = data['No-show']

# ===============================
# Split dataset
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# Train Logistic Regression
# ===============================
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_acc, log_cm, log_report = evaluate_model(log_model, X_test, y_test)

# ===============================
# Train Decision Tree
# ===============================
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)
dt_acc, dt_cm, dt_report = evaluate_model(dt_model, X_test, y_test)

# ===============================
# Train Random Forest
# ===============================
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_acc, rf_cm, rf_report = evaluate_model(rf_model, X_test, y_test)

# ===============================
# Print Model Comparison
# ===============================
print("Model Accuracy Comparison")
print("--------------------------")
print("Logistic Regression:", log_acc)
print("Decision Tree:", dt_acc)
print("Random Forest:", rf_acc)

# ===============================
# Select Best Model (Random Forest)
# ===============================
best_model = rf_model

# ===============================
# Save Model
# ===============================
with open('model/model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print("\nModel saved successfully!")

# ===============================
# Save Feature Importance
# ===============================
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

feature_importance.to_csv('model/feature_importance.csv', index=False)

print("Feature importance saved!")

# Save model accuracies
model_comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree", "Random Forest"],
    "Accuracy": [log_acc, dt_acc, rf_acc]
})

model_comparison.to_csv("model/model_comparison.csv", index=False)

print("Model comparison saved!")

# Save confusion matrix

rf_cm_array = rf_cm  # confusion matrix from evaluation

np.save("model/confusion_matrix.npy", rf_cm_array)

print("Confusion matrix saved!")