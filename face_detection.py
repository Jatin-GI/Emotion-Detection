import cv2
from ultralytics import YOLO
import torch
import numpy as np

# Load YOLOv8 model
model = YOLO('runs/detect/train/weights/best.pt')

# Open webcam
cap = cv2.VideoCapture(0)

# Class names used in training
class_names = ["fear", "happy", "neutral", "sad"]

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run inference
    results = model(frame, conf=0.15, iou=0.4, imgsz=900)
    
    for r in results:
        boxes = r.boxes
        
        if boxes is None or len(boxes) == 0:
            continue
        
        # Filter out neutral faces if there are emotional expressions detected
        filtered_boxes = []
        has_emotions = False
        
        # First pass: check if there are any emotional expressions
        for box in boxes:
            cls_id = int(box.cls[0])
            class_name = class_names[cls_id]
            if class_name in ["sad", "happy", "fear"]:
                has_emotions = True
                break
        
        # Second pass: filter boxes based on emotion presence
        for box in boxes:
            cls_id = int(box.cls[0])
            class_name = class_names[cls_id]
            
            # If emotions exist, skip neutral faces
            if has_emotions and class_name == "neutral":
                continue
            
            filtered_boxes.append(box)
        
        # Keep track of used Y positions across all boxes to prevent overlap
        global_used_y_positions = set()
        
        for i, box in enumerate(filtered_boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Get class prediction and confidence for this box
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            
            # Create label
            label = f"{class_names[cls_id]} ({conf:.2f})"
            
            # Calculate text size for better positioning
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            
            # Find non-overlapping Y position
            y_offset = max(y1 - 10, text_height + 5)  # Ensure text is not above frame
            
            # Check for overlap with existing text
            while y_offset in global_used_y_positions or any(abs(y_offset - used_y) < 30 for used_y in global_used_y_positions):
                y_offset += 30  # Move down if overlapping
                # If text goes below the box, move it inside the box
                if y_offset > y2:
                    y_offset = y1 + 25
                    break
            
            global_used_y_positions.add(y_offset)
            
            # Draw text background for better visibility
            cv2.rectangle(frame, (x1, y_offset - text_height - 5), 
                         (x1 + text_width + 10, y_offset + 5), (0, 0, 0), -1)
            
            # Draw text
            cv2.putText(frame, label, (x1 + 5, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Show the final frame
    cv2.imshow("Facial Expression Detection", frame)
    
    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()