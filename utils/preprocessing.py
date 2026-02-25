import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess_data(filepath):
    # Load dataset
    df = pd.read_csv(filepath)

    # Drop unnecessary columns
    df = df.drop(['PatientId', 'AppointmentID'], axis=1)

    # Convert target variable (Yes=1, No=0)
    df['No-show'] = df['No-show'].map({'Yes': 1, 'No': 0})

    # Convert date columns to datetime
    df['ScheduledDay'] = pd.to_datetime(df['ScheduledDay'])
    df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'])

    # Create Waiting_Time feature
    df['Waiting_Time'] = (df['AppointmentDay'] - df['ScheduledDay']).dt.days

    # Remove negative waiting times
    df = df[df['Waiting_Time'] >= 0]

    # Encode Gender
    df['Gender'] = df['Gender'].map({'M': 1, 'F': 0})

    # Encode Neighbourhood
    le = LabelEncoder()
    df['Neighbourhood'] = le.fit_transform(df['Neighbourhood'])

    # Drop original date columns
    df = df.drop(['ScheduledDay', 'AppointmentDay'], axis=1)

    # Remove missing values
    df = df.dropna()

    return df