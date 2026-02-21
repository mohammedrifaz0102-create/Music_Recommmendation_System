import cv2
import numpy as np
import pandas as pd
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
import librosa
import pygame
import random
import time
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim

pygame.init()
pygame.mixer.init()

face_model = load_model("face_emotion_cnn.h5")  
music_model = load_model("music_emotion_cnn.h5")

emotion_labels = ["angry", "disgust", "happy", "sad", "neutral"]

songs_df = pd.read_csv("classified_songs.csv")

def get_facial_emotion():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return "neutral"

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not capture frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        detected_emotion = "neutral"

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = np.expand_dims(face, axis=0)
            face = np.expand_dims(face, axis=-1)

            prediction = face_model.predict(face)
            detected_emotion = emotion_labels[np.argmax(prediction)]

            # Draw bounding box around the face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
            # Display emotion label
            cv2.putText(frame, detected_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.9, (0, 255, 0), 2)

        # Show the frame with face and emotion label
        cv2.imshow("Facial Emotion Recognition", frame)

        # Press 'q' to exit the window
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    
    return detected_emotion



class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.fc(x)


class SongRecommender:
    def __init__(self):
        self.memory = deque(maxlen=1000)
        self.gamma = 0.95  
        self.model = DQN(5, len(songs_df))
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()

    def store_feedback(self, state, action, reward, next_state):
        self.memory.append((state, action, reward, next_state))

    def train(self):
        if len(self.memory) < 50:
            return

        batch = random.sample(self.memory, 50)
        for state, action, reward, next_state in batch:
            q_values = self.model(torch.tensor(state, dtype=torch.float32))
            next_q_values = self.model(torch.tensor(next_state, dtype=torch.float32))

            target = reward + self.gamma * torch.max(next_q_values).detach()

            loss = self.criterion(q_values[action].unsqueeze(0), target.unsqueeze(0))

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def recommend_song(self, emotion):
        song_list = songs_df[songs_df["Predicted Emotion"] == emotion]["Filename"].tolist()

        if not song_list:
            print(f"No songs found for emotion: {emotion}. Falling back to neutral songs.")
            song_list = songs_df[songs_df["Predicted Emotion"] == "neutral"]["Filename"].tolist()

        return random.choice(song_list) if song_list else None


recommender = SongRecommender()

def play_music():
    current_song = None
    emotion_queue = deque(maxlen=5)

    while True:
        detected_emotion = get_facial_emotion()
        emotion_queue.append(detected_emotion)
        print(f"🎭 Detected Emotion: {detected_emotion}")

        if detected_emotion == "disgust":
            pygame.mixer.music.stop()
            current_song = None

        if not pygame.mixer.music.get_busy():
            if current_song is None or detected_emotion != "disgust":
                song = recommender.recommend_song(detected_emotion)
                print(f"🎵 Recommended Song: {song}")

                if song:
                    song_path = os.path.abspath(os.path.join("dataset", song))

                    if os.path.exists(song_path):  
                        pygame.mixer.music.load(song_path)
                        pygame.mixer.music.play()
                        current_song = song
                        print(f"▶ Playing: {song}")
                    else:
                        print(f"⚠ Error: File {song_path} not found.")

        time.sleep(0)

if __name__ == "__main__":
    play_music()
