import cv2
import numpy as np
import os
import mediapipe as mp
from utils import mediapipe_detection, landmarks_data, prob_viz
from models import load_model
from sklearn.preprocessing import MinMaxScaler # Import scaler

if __name__ == "__main__":
    sequence = []
    sentence = []
    predictions = []
    frame_count = 0
    res = None
    thresh = 0.25

    # --- SETUP NECESSARY FOR MODEL CONSISTENCY ---
    
    # 1. Get actions in sorted order (must match training order)
    actions = sorted(os.listdir('greetings_data'))
    
    # 2. Initialize and fit the scaler (crucial for real-time normalization)
    scaler = MinMaxScaler()
    # Fit the scaler to an array matching the sequence shape (1 sample, 150 features)
    # The shape is (1, 150) because keypoints are flattened (30 frames * 50 keypoints * 3 coords = ~150 features)
    dummy_keypoints = np.zeros((1, 150)) 
    scaler.fit(dummy_keypoints) 
    
    # --- END SETUP ---

    mp_holistic = mp.solutions.holistic
    
    # FIX: Load the LSTM model you actually trained (lstm_v3)
    model = load_model('lstm_v3', pretrained=True, training=False) 
    
    cap = cv2.VideoCapture(0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    
    # Add a mandatory wait key for the window manager to initialize the camera
    cv2.waitKey(1)

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():

            ret, frame = cap.read()
            frame_count += 1

            if frame is None:
                print("Warning: Camera stream failed to provide a frame.")
                break

            if ret:
                # 1. Make detections
                image, results = mediapipe_detection(frame, holistic)

                # 2. Prediction logic
                keypoints = landmarks_data(results)
                
                # CRUCIAL: Normalize keypoints before prediction
                # Reshape keypoints from (150,) to (1, 150) for the scaler, then back to (150,)
                keypoints = scaler.transform(keypoints.reshape(1, -1))[0]
                
                sequence.append(keypoints)

                if len(sequence) == 30:
                    res = model.predict(np.expand_dims(sequence, axis=0))[0]
                    sequence = []

                    if res[np.argmax(res)] > thresh:

                        if len(sentence) > 0:
                            if actions[np.argmax(res)] != sentence[-1]:
                                sentence.append(actions[np.argmax(res)])
                        else:
                            sentence.append(actions[np.argmax(res)])

                        if len(sentence) > 5:
                            sentence = sentence[-5:]

                # Viz probabilities
                image = prob_viz(res, actions, image)

                # Draw predicted sentence
                cv2.rectangle(image, (0, 0), (width, 40), (0, 0, 0), -1)
                cv2.putText(image, ' '.join(sentence), (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2,
                            cv2.LINE_AA)

                # Show to screen
                cv2.imshow('OpenCV Feed', image)

                # Break gracefully
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break

            elif ret is False:
                break
                
    cap.release()
    cv2.destroyAllWindows()