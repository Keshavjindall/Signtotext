import os
import pickle
import mediapipe as mp
import cv2

DATA_DIR = './data'

# Check dataset exists
if not os.path.exists(DATA_DIR):
    print("❌ 'data' folder not found.")
    exit()

print("📦 Processing dataset...")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

data = []
labels = []

for dir_ in os.listdir(DATA_DIR):
    class_path = os.path.join(DATA_DIR, dir_)

    if not os.path.isdir(class_path):
        continue

    for img_path in os.listdir(class_path):

        img = cv2.imread(os.path.join(class_path, img_path))
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        # ✅ Only accept EXACTLY ONE hand
        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 1:

            hand_landmarks = results.multi_hand_landmarks[0]

            x_ = []
            y_ = []
            data_aux = []

            # Collect coordinates
            for lm in hand_landmarks.landmark:
                x_.append(lm.x)
                y_.append(lm.y)

            # Normalize
            for lm in hand_landmarks.landmark:
                data_aux.append(lm.x - min(x_))
                data_aux.append(lm.y - min(y_))

            # ✅ Ensure fixed size
            if len(data_aux) == 42:
                data.append(data_aux)
                labels.append(int(dir_))

print(f"📊 Total valid samples: {len(data)}")

# Save pickle
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("✅ data.pickle created successfully!")