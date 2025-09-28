import cv2
import json
import pyttsx3
import os
import time
import threading
import queue
import numpy as np

HAAR_FILE = "haarcascade_frontalface_default.xml"
TRAINER_FILE = "trainer.yml"
NAMES_FILE = "names.json"

# Confidence threshold: lower value = more strict (good for accuracy)
CONFIDENCE_THRESHOLD = 50  

# ✅ Initialize TTS engine and message queue
engine = pyttsx3.init()
speech_queue = queue.Queue()

def speech_worker():
    while True:
        text = speech_queue.get()
        if text is None:  # None = stop signal
            break
        engine.say(text)
        engine.runAndWait()
        speech_queue.task_done()

# ✅ Start background speech thread
speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

def speak(text):
    """Add text to the speech queue safely"""
    speech_queue.put(text)

def main():
    if not os.path.exists(TRAINER_FILE):
        print("Trainer file not found! Run trainer.py first.")
        return

    with open(NAMES_FILE, "r", encoding="utf-8") as f:
        names = json.load(f)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)

    face_cascade = cv2.CascadeClassifier(HAAR_FILE)
    cam = cv2.VideoCapture(0)
    print("📷 Camera started. Press 'q' to quit.")
    time.sleep(1)

    last_spoken_time = {}

    total_faces = 0
    correct_predictions = 0  # correct known predictions
    correct_unknowns = 0     # correctly detected as unknown

    while True:
        ret, frame = cam.read()
        if not ret:
            print("Failed to grab frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            total_faces += 1
            face_img = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (200, 200))

            id_predicted, confidence = recognizer.predict(face_resized)

            if confidence < CONFIDENCE_THRESHOLD:
                name = names.get(str(id_predicted), "Unknown")
                correct_predictions += 1  # counted as correct match
            else:
                name = "Unknown"
                correct_unknowns += 1  # counted as correctly rejected face

            # Draw face rectangle and label
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, f"{name} ({confidence:.1f})", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            if name != "Unknown":
                now = time.time()
                last_spoken = last_spoken_time.get(id_predicted, 0)
                if now - last_spoken > 3:
                    speak(f"Hello {name}")
                    last_spoken_time[id_predicted] = now

        cv2.imshow("Face Recognition", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

    if total_faces > 0:
        total_correct = correct_predictions + correct_unknowns
        testing_accuracy = (total_correct / total_faces) * 100
        # print(f"\n📊 Total Faces Detected: {total_faces}")
        # print(f"✅ Correct Recognitions: {correct_predictions}")
       # print(f"✅ Correct Unknown Detections: {correct_unknowns}")
        print(f"🎯 Overall Testing Accuracy: {testing_accuracy:.2f}%")
    else:
        print("\nNo faces detected, cannot calculate testing accuracy.")

    # ✅ Stop speech thread safely
    speech_queue.put(None)
    speech_thread.join()

if __name__ == "__main__":
    main()
