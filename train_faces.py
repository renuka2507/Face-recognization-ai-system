import cv2
import os
import numpy as np
import pickle

dataset_path = "dataset_faces"

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []

label_dict = {}
label_id = 0

print("Training started...")

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    label_dict[label_id] = person

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        # FIX: ensure correct format
        img = cv2.resize(img, (200, 200))
        img = np.array(img, dtype="uint8")

        faces.append(img)
        labels.append(label_id)

    label_id += 1

# 🔥 IMPORTANT FIX: convert properly (NOT object dtype)
faces = np.array(faces, dtype="uint8")
labels = np.array(labels)

if len(faces) == 0:
    print("No training data found!")
    exit()

recognizer.train(faces, labels)

os.makedirs("models", exist_ok=True)

recognizer.save("models/face_model.yml")

with open("models/labels.pkl", "wb") as f:
    pickle.dump(label_dict, f)

print("Training completed successfully!")