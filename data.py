# ============================
# Import Required Libraries
# ============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ============================
# Load Dataset
# ============================
df = pd.read_csv("heart.csv")

# Display first few rows
print("Dataset Preview:")
print(df.head())

# ============================
# Preprocess Data
# ============================
# Drop missing values if any
df.dropna(inplace=True)

# Encode categorical columns if present
df = pd.get_dummies(df, drop_first=True)

# Separate features and target (last column assumed as target)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================
# 1️⃣ Train a Decision Tree Classifier
# ============================
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

# Predictions
y_pred_dt = dt.predict(X_test)

# Evaluation
print("\nDecision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print("\nClassification Report (Decision Tree):")
print(classification_report(y_test, y_pred_dt))

# Confusion Matrix
sns.heatmap(confusion_matrix(y_test, y_pred_dt), annot=True, fmt='d', cmap='Blues')
plt.title("Decision Tree Confusion Matrix")
plt.show()

# ============================
# Visualize the Decision Tree
# ============================
plt.figure(figsize=(15, 10))
plot_tree(dt, filled=True, feature_names=X.columns, class_names=True, rounded=True, fontsize=8)
plt.title("Decision Tree Visualization")
plt.show()

# ============================
# 2️⃣ Analyze Overfitting & Control Tree Depth
# ============================
train_acc = []
test_acc = []
depth_range = range(1, 15)

for depth in depth_range:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    train_acc.append(model.score(X_train, y_train))
    test_acc.append(model.score(X_test, y_test))

plt.plot(depth_range, train_acc, label='Train Accuracy', marker='o')
plt.plot(depth_range, test_acc, label='Test Accuracy', marker='o')
plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.title("Overfitting Analysis (Decision Tree Depth)")
plt.legend()
plt.show()

# ============================
# 3️⃣ Train a Random Forest Classifier
# ============================
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Evaluation
print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("\nClassification Report (Random Forest):")
print(classification_report(y_test, y_pred_rf))

# ============================
# 4️⃣ Interpret Feature Importances
# ============================
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances.nlargest(10).plot(kind='barh', color='teal')
plt.title("Top 10 Feature Importances (Random Forest)")
plt.show()

# ============================
# 5️⃣ Evaluate using Cross-Validation
# ============================
cv_scores_dt = cross_val_score(dt, X, y, cv=5)
cv_scores_rf = cross_val_score(rf, X, y, cv=5)

print("\nCross-Validation (Decision Tree):", cv_scores_dt)
print("Mean CV Accuracy (Decision Tree):", cv_scores_dt.mean())

print("\nCross-Validation (Random Forest):", cv_scores_rf)
print("Mean CV Accuracy (Random Forest):", cv_scores_rf.mean())

# ============================
# Final Comparison
# ============================
print("\nSummary Comparison:")
print(f"Decision Tree Accuracy: {accuracy_score(y_test, y_pred_dt):.3f}")
print(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred_rf):.3f}")
print(f"Best Model: {'Random Forest' if accuracy_score(y_test, y_pred_rf) > accuracy_score(y_test, y_pred_dt) else 'Decision Tree'}")
