
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("Crop_recommendation.csv")

X = df.drop("label", axis=1)
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    
    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

results = []
best_accuracy = 0
best_model = None
best_name = ""

# Train and evaluate
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2)
    })

    print("\nModel:", name)
    print("Accuracy:", round(accuracy * 100, 2), "%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

# Save best model
joblib.dump(best_model, "crop_model.pkl")

# Save comparison results
result_df = pd.DataFrame(results)
result_df.to_csv("model_results.csv", index=False)

print("\n-----------------------------")
print("BEST MODEL:", best_name)
print("BEST ACCURACY:", round(best_accuracy * 100, 2), "%")
print("Model saved successfully!")
print("-----------------------------")

print("\nClassification Report:")
print(classification_report(
    y_test, best_model.predict(X_test)
))
