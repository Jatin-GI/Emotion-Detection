# from ultralytics import YOLO
# import cv2

# # Load YOLO model
# model = YOLO("runs/detect/train/weights/best.pt")
# class_names = ["fear", "happy", "neutral", "sad"]

# # Load Haar cascades
# face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
# smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +"haarcascade_smile.xml")

# # Load image
# image_path = "WIN_20250729_19_02_03_Pro.jpg"
# image = cv2.imread(image_path)
# gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# # Detect faces
# faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

# # Loop over detected faces
# for (x, y, w, h) in faces:
#     face_roi = image[y:y+h, x:x+w]
#     gray_face = gray[y:y+h, x:x+w]

#     # Optional: Smile detection within the face
#     smiles = smile_cascade.detectMultiScale(gray_face, scaleFactor=1.7, minNeighbors=22)
#     smile_detected = len(smiles) > 0

#     # YOLO prediction on face region
#     results = model.predict(face_roi, conf=0.1, verbose=False)

#     for result in results:
#         for box in result.boxes:
#             cls_id = int(box.cls[0])
#             conf = float(box.conf[0])
#             emotion_label = class_names[cls_id]

#             # Optionally adjust emotion label if smile is detected
#             if smile_detected and emotion_label in ["neutral", "sad"]:
#                 emotion_label = "happy"
#                 conf = max(conf, 0.9)

#             label = f"{emotion_label} {conf:.2f}"

#             # Convert box to full image coordinates
#             x1, y1, x2, y2 = map(int, box.xyxy[0])
#             x1 += x
#             x2 += x
#             y1 += y
#             y2 += y

#             # Draw bounding box
#             color = (0, 255, 0) if conf >= 0.5 else (0, 0, 255)
#             cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

#             # Label background
#             (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
#             cv2.rectangle(image, (x1, y1 - text_h - 6), (x1 + text_w + 4, y1), color, -1)
#             cv2.putText(image, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

# # Display
# cv2.imshow("Emotion Detection + Smile Adjustment", image)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


from ultralytics import YOLO
import cv2
import numpy as np
import os

class EmotionDetector:
    def __init__(self, model_path="runs/detect/train/weights/best.pt"):
        """Initialize the emotion detector with YOLO model and Haar cascades."""
        # Load YOLO model
        try:
            self.model = YOLO(model_path)
            print(f"✓ YOLO model loaded successfully from {model_path}")
        except Exception as e:
            print(f"✗ Error loading YOLO model: {e}")
            raise
        
        self.class_names = ["fear", "happy", "neutral", "sad"]
        
        # Load Haar cascades with error handling
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.smile_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_smile.xml"
            )
            
            if self.face_cascade.empty() or self.smile_cascade.empty():
                raise Exception("Failed to load Haar cascade files")
            print("✓ Haar cascades loaded successfully")
            
        except Exception as e:
            print(f"✗ Error loading Haar cascades: {e}")
            raise
    
    def detect_emotions_in_image(self, image_path, output_path=None):
        """Detect emotions in a single image."""
        # Check if image exists
        if not os.path.exists(image_path):
            print(f"✗ Image not found: {image_path}")
            return None
        
        # Load and validate image
        image = cv2.imread(image_path)
        if image is None:
            print(f"✗ Failed to load image: {image_path}")
            return None
        
        print(f"✓ Image loaded: {image_path} (Shape: {image.shape})")
        
        # Create a copy for processing
        result_image = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces with improved parameters
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.05,  # More sensitive detection
            minNeighbors=4,    # Reduced for better detection
            minSize=(30, 30),  # Minimum face size
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        print(f"✓ Detected {len(faces)} face(s)")
        
        if len(faces) == 0:
            print("ℹ No faces detected. Try adjusting detection parameters.")
            return result_image
        
        # Process each detected face
        emotions_detected = []
        
        for i, (x, y, w, h) in enumerate(faces):
            print(f"\nProcessing face {i+1}/{len(faces)}...")
            
            # Extract face region with padding
            padding = 10
            y_start = max(0, y - padding)
            y_end = min(image.shape[0], y + h + padding)
            x_start = max(0, x - padding)
            x_end = min(image.shape[1], x + w + padding)
            
            face_roi = image[y_start:y_end, x_start:x_end]
            gray_face = gray[y:y+h, x:x+w]
            
            # Smile detection with optimized parameters
            smiles = self.smile_cascade.detectMultiScale(
                gray_face, 
                scaleFactor=1.8, 
                minNeighbors=20,
                minSize=(25, 25)
            )
            smile_detected = len(smiles) > 0
            smile_confidence = len(smiles) * 0.1  # Basic confidence based on detections
            
            print(f"  Smile detected: {smile_detected} (detections: {len(smiles)})")
            
            # YOLO emotion prediction
            try:
                results = self.model.predict(face_roi, conf=0.05, verbose=False, imgsz=640)
                
                best_emotion = None
                best_conf = 0
                
                for result in results:
                    if result.boxes is not None and len(result.boxes) > 0:
                        for box in result.boxes:
                            cls_id = int(box.cls[0])
                            conf = float(box.conf[0])
                            emotion_label = self.class_names[cls_id]
                            
                            if conf > best_conf:
                                best_conf = conf
                                best_emotion = emotion_label
                
                # Apply smile correction logic
                final_emotion = best_emotion if best_emotion else "neutral"
                final_conf = best_conf
                
                if smile_detected:
                    if final_emotion in ["neutral", "sad", "fear"]:
                        print(f"  Smile override: {final_emotion} -> happy")
                        final_emotion = "happy"
                        final_conf = max(final_conf, 0.7 + smile_confidence)
                    elif final_emotion == "happy":
                        # Boost confidence if smile aligns with happy prediction
                        final_conf = min(0.95, final_conf + smile_confidence)
                
                emotions_detected.append({
                    'emotion': final_emotion,
                    'confidence': final_conf,
                    'smile_detected': smile_detected,
                    'bbox': (x, y, w, h)
                })
                
                print(f"  Final prediction: {final_emotion} ({final_conf:.2f})")
                
            except Exception as e:
                print(f"  ✗ Error in YOLO prediction: {e}")
                final_emotion = "unknown"
                final_conf = 0.0
            
            # Draw results on image
            self._draw_detection(result_image, x, y, w, h, final_emotion, final_conf, smile_detected)
        
        # Save result if output path provided
        if output_path:
            cv2.imwrite(output_path, result_image)
            print(f"✓ Result saved to: {output_path}")
        
        return result_image, emotions_detected
    
    def _draw_detection(self, image, x, y, w, h, emotion, confidence, smile_detected):
        """Draw bounding box and labels on the image."""
        # Color coding based on confidence and emotion
        if confidence >= 0.7:
            color = (0, 255, 0)  # Green for high confidence
        elif confidence >= 0.4:
            color = (0, 255, 255)  # Yellow for medium confidence
        else:
            color = (0, 0, 255)  # Red for low confidence
        
        # Draw face bounding box
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        
        # Prepare label
        label = f"{emotion} {confidence:.2f}"
        if smile_detected:
            label += " 😊"
        
        # Calculate text size and position
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        
        # Draw label background
        label_y = y - text_h - 10 if y - text_h - 10 > 0 else y + h + text_h + 10
        cv2.rectangle(image, (x, label_y - text_h - 5), (x + text_w + 10, label_y + 5), color, -1)
        
        # Draw label text
        cv2.putText(image, label, (x + 5, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Draw emotion icon (simple colored circle)
        emotion_colors = {
            'happy': (0, 255, 255),    # Yellow
            'sad': (255, 0, 0),        # Blue
            'fear': (0, 0, 255),       # Red
            'neutral': (128, 128, 128)  # Gray
        }
        icon_color = emotion_colors.get(emotion, (255, 255, 255))
        cv2.circle(image, (x + w - 15, y + 15), 8, icon_color, -1)

def main():
    """Main function to run emotion detection."""
    try:
        # Initialize detector
        detector = EmotionDetector()
        
        # Process image
        image_path = "diff_faces4.jpg"
        output_path = "emotion_detection_result.jpg"
        
        result = detector.detect_emotions_in_image(image_path, output_path)
        
        if result is not None:
            result_image, emotions = result
            
            # Print summary
            print(f"\n{'='*50}")
            print("DETECTION SUMMARY:")
            print(f"{'='*50}")
            for i, emotion_data in enumerate(emotions):
                print(f"Face {i+1}: {emotion_data['emotion']} "
                      f"({emotion_data['confidence']:.2f}) "
                      f"{'[Smile detected]' if emotion_data['smile_detected'] else ''}")
            
            # Display result
            # Resize image if too large
            height, width = result_image.shape[:2]
            if width > 1200 or height > 800:
                scale = min(1200/width, 800/height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                result_image = cv2.resize(result_image, (new_width, new_height))
            
            cv2.imshow("Enhanced Emotion Detection", result_image)
            print(f"\nPress any key to close the window...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"✗ Error in main execution: {e}")

if __name__ == "__main__":
    main()