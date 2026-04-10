import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("📦 Loading dataset...")

# Load dataset
try:
    data_dict = pickle.load(open('./data.pickle', 'rb'))
except Exception as e:
    print("❌ Error loading data.pickle:", e)
    exit()

# Extract data
data = data_dict.get('data', [])
labels = data_dict.get('labels', [])

# ✅ Safety checks
if len(data) == 0:
    print("❌ No data found. Run create_dataset.py first.")
    exit()

if len(data) != len(labels):
    print("❌ Data and labels size mismatch.")
    exit()

print(f"📊 Total samples: {len(data)}")

# ✅ Convert to numpy (fixed size expected: 42 features)
try:
    X = np.asarray(data, dtype=np.float32)
    y = np.asarray(labels)
except Exception as e:
    print("❌ Error converting data to numpy:", e)
    print("👉 Likely inconsistent feature lengths. Re-run create_dataset.py.")
    exit()

# Debug shape
print(f"📐 Feature shape: {X.shape}")

# ✅ Train-test split
try:
    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        shuffle=True,
        stratify=y
    )
except Exception as e:
    print("❌ Error during train-test split:", e)
    exit()

print("🚀 Training model...")

# ✅ Model (you can tweak later)
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train
model.fit(x_train, y_train)

# Predict
y_pred = model.predict(x_test)

# Accuracy
score = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {score * 100:.2f}%")

# ✅ Save model
try:
    with open('model.p', 'wb') as f:
        pickle.dump({'model': model}, f)
    print("💾 Model saved as model.p")
except Exception as e:
    print("❌ Error saving model:", e)