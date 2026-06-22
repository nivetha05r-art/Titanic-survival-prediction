import pandas as pd
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("train.csv")

# Select Required Columns
df = df[[
    "Survived",
    "Pclass",
    "Sex",
    "Age",
    "Fare"
]]

print(df.head())

# Handle Missing Values
df["Age"] = df["Age"].fillna(df["Age"].mean())

print(df.isnull().sum())

# Convert Gender to Numeric
df["Sex"] = df["Sex"].map({
    "male": 0,
    "female": 1
})

print(df.head())

# Features and Target
X = df[["Pclass", "Sex", "Age", "Fare"]]
y = df["Survived"]

# Split Dataset
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Model Trained Successfully!")

# Test Predictions
predictions = model.predict(X_test)

# Accuracy
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:")
print(round(accuracy * 100, 2), "%")

# User Prediction
while True:
    print("\n===== Titanic Survival Predictor =====")
    print("1. Predict Survival")
    print("2. Exit")

    choice = input("Enter your choice: ")

    if choice == "1":
        pclass = int(input("Passenger Class (1,2,3): "))
        sex = int(input("Gender (0=Male, 1=Female): "))
        age = float(input("Age: "))
        fare = float(input("Fare: "))

        new_passenger = pd.DataFrame(
            [[pclass, sex, age, fare]],
            columns=["Pclass", "Sex", "Age", "Fare"]
        )

        result = model.predict(new_passenger)

        if result[0] == 1:
            print("Prediction: Survived")
        else:
            print("Prediction: Did Not Survive")

    elif choice == "2":
        print("Thank you!")
        break

    else:
        print("Invalid Choice")

# Survival Distribution Chart
survival_count = df["Survived"].value_counts()

plt.figure(figsize=(5, 5))
survival_count.plot(kind="pie", autopct="%1.1f%%")

plt.title("Survival Distribution")
plt.ylabel("")

plt.savefig("survival_distribution.png")
plt.show()

# Gender Survival Chart
gender_survival = pd.crosstab(df["Sex"], df["Survived"])

gender_survival.plot(kind="bar")

plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Count")

plt.savefig("gender_survival.png")
plt.show()

# Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_[0]
})

print("\nFeature Importance:")
print(importance)
