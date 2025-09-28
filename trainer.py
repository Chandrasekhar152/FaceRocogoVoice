# trainer.py
import cv2
import numpy as np
import os
import json

DATASET_DIR = "dataset"
NAMES_FILE = "names.json"
TRAINER_FILE = "trainer.yml"
# Ensure the dataset directory exists before training the model
def train_model(): # Function to train the face recognizer model
    if not os.path.exists(DATASET_DIR):
        print("Dataset folder not found. Run creator.py first!")
        return
    # Initialize the LBPH face recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = [] # List to hold face images
    ids = [] # List to hold corresponding IDs
# Load images and labels from dataset folder
    print("Loading images for training...")
    for filename in os.listdir(DATASET_DIR): # Iterate through dataset directory
        if filename.startswith("User.") and filename.endswith(".jpg"): # Ensure correct file format
            path = os.path.join(DATASET_DIR, filename) # Full path to image file 
            gray_img = cv2.imread(path, cv2.IMREAD_GRAYSCALE) # Read image in grayscale
            id_str = filename.split(".")[1] # Extract ID from filename
            faces.append(gray_img) # Append image to faces list
            ids.append(int(id_str))
# Check if we have images to train on
    if len(faces) == 0:
        print("No images found in dataset folder!")
        return
# Train the model and save it
    print(f"Training model with {len(faces)} images...")
    recognizer.train(faces, np.array(ids)) #
    recognizer.save(TRAINER_FILE)
    print(f"✅ Model trained successfully and saved to {TRAINER_FILE}")

    # Show available names if names.json exists
    if os.path.exists(NAMES_FILE):# Check if names.json exists
        with open(NAMES_FILE, "r", encoding="utf-8") as f: # Open names.json
            names = json.load(f)
        print(f"Trained IDs: {names}")
    else:
        print("No names.json file found. But trainer.yml is created.")

if __name__ == "__main__":
    train_model()