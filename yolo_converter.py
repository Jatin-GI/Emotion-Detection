import os
import cv2
from tqdm import tqdm

# Root directory containing train/test folders
input_root = r"C:\Users\jatin\OneDrive\Desktop\emotion detection"

# YOLOv8 formatted output structure
output_root = "yolo_dataset"
splits = ["train_subset", "test_subset"]  # Folders inside kaggle_emotion_data

# Emotion label mapping
emotion_classes = {
    "fear": 0,
    "happy": 1,
    "neutral": 2,
    "sad": 3,
}
# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Process both train and test folders
for split in splits:
    input_split_path = os.path.join(input_root, split)
    output_img_dir = os.path.join(output_root, "images", split)
    output_lbl_dir = os.path.join(output_root, "labels", split)

    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_lbl_dir, exist_ok=True)

    # Loop over emotion subfolders like angry, happy inside each split
    for emotion_folder in os.listdir(input_split_path):
        label_id = emotion_classes.get(emotion_folder)
        if label_id is None:
            continue

        folder_path = os.path.join(input_split_path, emotion_folder)
        for img_name in tqdm(os.listdir(folder_path), desc=f"{split}/{emotion_folder}"):
            try:
                img_path = os.path.join(folder_path, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    continue

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

                if len(faces) == 0:
                    continue  # No face detected

                (x, y, w, h) = faces[0]  # Take first face only
                img_h, img_w = img.shape[:2]
                x_center = (x + w / 2) / img_w
                y_center = (y + h / 2) / img_h
                w_norm = w / img_w
                h_norm = h / img_h

                # Save image
                out_img_path = os.path.join(output_img_dir, img_name)
                cv2.imwrite(out_img_path, img)

                # Save YOLO label
                out_txt_path = os.path.join(output_lbl_dir, img_name.rsplit(".", 1)[0] + ".txt")
                with open(out_txt_path, "w") as f:
                    f.write(f"{label_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

            except Exception as e:
                print(f"Error with {img_name}: {e}")
