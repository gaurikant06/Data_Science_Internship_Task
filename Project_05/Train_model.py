import os
import joblib
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load Titanic dataset
df = sns.load_dataset("titanic")[["pclass", "sex", "age", "fare", "survived"]].copy()

# Clean missing values and encode 'sex' matching app.py (female=1, male=0)
df["age"] = df["age"].fillna(df["age"].median())
df["fare"] = df["fare"].fillna(df["fare"].median())
df["sex"] = df["sex"].map({"female": 1, "male": 0})

FEATURES = ["pclass", "sex", "age", "fare"]
X = df[FEATURES]
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Decision Tree model
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

# Save model.joblib in the exact same folder as this script
save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")
joblib.dump(model, save_path)

print("model.joblib saved successfully at:", save_path)