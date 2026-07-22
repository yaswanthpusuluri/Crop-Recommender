import pandas as pd
import pickle

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# ==============================
# 1️⃣ Load Dataset
# ==============================
df = pd.read_csv("Crop_recommendation.csv")

# Remove duplicates (good practice)
df = df.drop_duplicates()

# ==============================
# 2️⃣ Encode Target Variable
# ==============================
le = LabelEncoder()
df["label"] = le.fit_transform(df["label"])

# Separate features and target
X = df.drop("label", axis=1)
y = df["label"]

# ==============================
# 3️⃣ Train-Test Split (Stratified)
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==============================
# 4️⃣ Create Pipeline
# ==============================
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC())
])

# ==============================
# 5️⃣ Hyperparameter Tuning
# ==============================
param_grid = {
    'svc__C': [0.1, 1, 10, 100],
    'svc__gamma': ['scale', 0.01, 0.1, 1],
    'svc__kernel': ['rbf']
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    n_jobs=-1,
    scoring='accuracy'
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("Best Parameters:", grid.best_params_)
print("Best Cross-Validation Score (GridSearch):", grid.best_score_)

# ==============================
# 6️⃣ Evaluate Model
# ==============================

# Training Accuracy
train_pred = best_model.predict(X_train)
print("Training Accuracy:", accuracy_score(y_train, train_pred))

# Test Accuracy
test_pred = best_model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, test_pred))

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, test_pred))

# ==============================
# 7️⃣ Proper Cross Validation (Fresh)
# ==============================
cv_scores = cross_val_score(pipeline, X, y, cv=5)

print("Cross Validation Scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())

# ==============================
# 8️⃣ Save Final Pipeline Model
# ==============================
with open("model.pkl", "wb") as file:
    pickle.dump(best_model, file)

print("Pipeline model saved successfully!")