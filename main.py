
import pandas as pd

# Load the Iris dataset
df = pd.read_csv("dataset/Iris.csv")

# Display first 5 rows
print("First 5 rows of the dataset:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
df.info()

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns)

# Display statistical information
print("\nStatistical Summary:")
print(df.describe())

# Count each flower species
print("\nSpecies Distribution:")
print(df["Species"].value_counts())

# Check unique flower species
print("\nUnique Species:")
print(df["Species"].unique())


# DATA PREPROCESSING

# Remove unnecessary Id column
df = df.drop("Id", axis=1)

# Separate features and target
X = df.drop("Species", axis=1)
y = df["Species"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())

# Split dataset into training and testing data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining and Testing Data:")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)


# MACHINE LEARNING MODEL TRAINING

from sklearn.tree import DecisionTreeClassifier

# Create the model
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed successfully!")

# MODEL TESTING AND EVALUATION

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Predict flower species using test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nPredicted Species:")
print(y_pred)

print("\nActual Species:")
print(y_test.values)

print("\nModel Accuracy:")
print(accuracy * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# CUSTOM FLOWER PREDICTION

print("\n--- Iris Flower Prediction System ---")

sepal_length = float(input("Enter Sepal Length (cm): "))
sepal_width = float(input("Enter Sepal Width (cm): "))
petal_length = float(input("Enter Petal Length (cm): "))
petal_width = float(input("Enter Petal Width (cm): "))

# Make prediction

# Prepare input with correct feature names
input_data = pd.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]],
    columns=X.columns
)

# Make prediction
prediction = model.predict(input_data)

print("\nPredicted Flower Species:", prediction[0])
