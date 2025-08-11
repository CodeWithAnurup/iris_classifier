import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


df = pd.read_csv("Iris.csv")

if 'Id' in df.columns:
    df = df.drop(columns=['Id'])

# Show first few rows
print(df.head())

# Dataset information
print(df.info())
print(df['Species'].value_counts())

# visualize feature relationships
sns.pairplot(df, hue="Species")
plt.suptitle("Iris Feature Distributions", y=1.02)
plt.show()

# Correlation heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(df.drop(columns=["Species"]).corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# Separate features 
X = df.drop('Species', axis=1)
y = df['Species']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize and train k-NN (k=3)
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# Predictn on test data
y_pred = knn.predict(X_test)

# Accuracy score
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.2f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, cmap='Blues', fmt='d',
            xticklabels=knn.classes_, yticklabels=knn.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Classificatn Report
print("Classification Report:")
print(classification_report(y_test, y_pred))


# --- Predict on Input ---

print("Enter Iris flower measurements:")

sepal_length = float(input("Sepal length (cm): "))
sepal_width = float(input("Sepal width (cm): "))
petal_length = float(input("Petal length (cm): "))
petal_width = float(input("Petal width (cm): "))

# single sample
sample = [[sepal_length, sepal_width, petal_length, petal_width]]


sample_scaled = scaler.transform(sample)

# Predictn
prediction = knn.predict(sample_scaled)
print(f"\n------> Predicted Species: **{prediction[0].capitalize()}**")
