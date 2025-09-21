import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv('smart_meter_data.csv')

# Preview data
print(df.head())

# Convert timestamp to datetime type
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Check class distribution for anomaly label
print(df['Anomaly_Label'].value_counts())

# Map anomaly label to binary: Normal=0, Abnormal=1
df['anomaly'] = df['Anomaly_Label'].map({'Normal': 0, 'Abnormal': 1})

# Feature selection - exclude timestamp and original label
features = ['Electricity_Consumed', 'Temperature', 'Humidity', 'Wind_Speed', 'Avg_Past_Consumption']

X = df[features]
y = df['anomaly']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Initialize and fit Isolation Forest for anomaly detection
model = IsolationForest(contamination=0.1, random_state=42)
model.fit(X_scaled)

# Predict anomalies: -1 for anomaly, 1 for normal
df['predicted'] = model.predict(X_scaled)
df['predicted'] = df['predicted'].map({1: 0, -1: 1})

# Print classification report
print(classification_report(y, df['predicted'], target_names=['Normal', 'Abnormal']))

# Plot anomaly vs time for visual inspection
plt.figure(figsize=(12, 6))
plt.plot(df['timestamp'], df['Electricity_Consumed'], label='Electricity Consumed')
plt.scatter(df[df['predicted'] == 1]['timestamp'], df[df['predicted'] == 1]['Electricity_Consumed'], color='red', label='Predicted Anomaly')
plt.legend()
plt.xlabel('Timestamp')
plt.ylabel('Electricity Consumed')
plt.title('Smart Meter Electricity Consumption with Anomaly Detection')
plt.show()
