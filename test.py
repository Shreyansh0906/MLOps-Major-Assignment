import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Load Data again to get the same test set
data = fetch_olivetti_faces()
X, y = data.data, data.target

# 2. Split Data (Must match training split 70/30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 3. Load the Saved Model
print("Loading model from savedmodel.pth...")
# Note: This requires savedmodel.pth to exist (run train.py first)
clf = joblib.load('savedmodel.pth')

# 4. Compute Accuracy
print("Predicting on test set...")
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Test Accuracy: {accuracy * 100:.2f}%")