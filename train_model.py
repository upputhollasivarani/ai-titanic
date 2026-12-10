from pathlib import Path
import joblib
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "titanic_model.pkl"
FEATURES_PATH = BASE_DIR / "model_features.pkl"

# The seaborn Titanic dataset is downloaded the first time this runs;
# an internet connection is required for this step.
print("Loading Titanic dataset...")
df = sns.load_dataset("titanic")

# Keep this feature list in exactly the same order as app.py.
FEATURES = [
    "pclass", "age", "sibsp", "parch", "fare", "adult_male",
    "alone", "sex_male", "embarked_Q", "embarked_S", "who_man", "who_woman"
]

# Create the same input features that app.py creates.
df["sex_male"] = (df["sex"] == "male").astype(int)
df["embarked_Q"] = (df["embarked"] == "Q").astype(int)
df["embarked_S"] = (df["embarked"] == "S").astype(int)
df["who_man"] = (df["who"] == "man").astype(int)
df["who_woman"] = (df["who"] == "woman").astype(int)

# Fill missing numeric values using training-data medians.
df["age"] = df["age"].fillna(df["age"].median())
df["fare"] = df["fare"].fillna(df["fare"].median())

X = df[FEATURES].astype(float)
y = df["survived"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=2000, solver="lbfgs")
model.fit(X_train, y_train)

print("Model fitted:", hasattr(model, "coef_"))
print(f"Test accuracy: {accuracy_score(y_test, model.predict(X_test)):.3f}")

# Save both files beside this script, regardless of the terminal's current folder.
joblib.dump(model, MODEL_PATH)
joblib.dump(FEATURES, FEATURES_PATH)
print(f"Saved model: {MODEL_PATH}")
print(f"Saved feature list: {FEATURES_PATH}")
print("Training complete. Now run: streamlit run app.py")
