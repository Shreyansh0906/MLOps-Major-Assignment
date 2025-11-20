import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Load Dataset
print("Loading Olivetti faces dataset...")
data = fetch_olivetti_faces()
X, y = data.data, data.target

# 2. Split Data (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 3. Train Decision Tree Model
print("Training Decision Tree Classifier...")
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# 4. Save Model
print("Saving model to savedmodel.pth...")
joblib.dump(clf, 'savedmodel.pth')
print("Model saved successfully.")