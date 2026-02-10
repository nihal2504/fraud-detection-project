import kagglehub
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

# --- STEP 1: LOAD DATA ---
print("Downloading dataset...")
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
csv_path = os.path.join(path, 'creditcard.csv')
df = pd.read_csv(csv_path)

# --- STEP 2: PREPROCESSING (ADD YOUR CODE HERE) ---
# 1. Scale Time and Amount
rob_scaler = RobustScaler()
df['scaled_amount'] = rob_scaler.fit_transform(df['Amount'].values.reshape(-1,1))
df['scaled_time'] = rob_scaler.fit_transform(df['Time'].values.reshape(-1,1))

# Drop the original unscaled columns
df.drop(['Time','Amount'], axis=1, inplace=True)

# 2. Define Features (X) and Target (y)
X = df.drop('Class', axis=1)
y = df['Class']

# 3. Create a 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- STEP 3: VERIFY ---
print(f"Training set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")
print("\nFirst 5 rows of processed data:")
print(df.head())
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# 1. Initialize the model
# 'balanced' helps the model learn from the minority (fraud) class
model = LogisticRegression(class_weight='balanced', max_iter=1000)

# 2. Train the model
print("\nTraining the model...")
model.fit(X_train, y_train)

# 3. Make predictions on the test set
y_pred = model.predict(X_test)

print("Training complete!")
print("\n--- Model Evaluation ---")
print(classification_report(y_test, y_pred))
conf_matrix = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(conf_matrix)
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Create the Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Normal', 'Fraud'], 
            yticklabels=['Normal', 'Fraud'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Credit Card Fraud Detection')

# 2. Save the plot as an image for your GitHub
plt.savefig('confusion_matrix.png')
print("\nVisualization saved as 'confusion_matrix.png'")
plt.show()
