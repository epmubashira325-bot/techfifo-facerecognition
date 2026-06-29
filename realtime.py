import cv2
import face_recognition
import pickle
import numpy as np

# Load saved face encodings
with open("encodings/faces.pkl", "rb") as file:
    data = pickle.load(file)

known_face_encodings = data["encodings"]

# Open webcam
video = cv2.VideoCapture(0)

if not video.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Press 'q' to quit.")

# Optimization variables
frame_count = 0
previous_face_locations = []
previous_face_names = []

while True:

    ret, frame = video.read()

    if not ret:
        break

    frame_count += 1

    # Process every 3rd frame
    if frame_count % 3 == 0:

        # Resize frame
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

        # Convert BGR to RGB
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        face_locations = face_recognition.face_locations(rgb_small_frame)

        # Generate encodings
        face_encodings = face_recognition.face_encodings(
            rgb_small_frame,
            face_locations
        )

        previous_face_locations = []
        previous_face_names = []

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):

            face_distances = face_recognition.face_distance(
                known_face_encodings,
                face_encoding
            )

            name = "Unknown"

            if len(face_distances) > 0:

                best_match_index = np.argmin(face_distances)
                best_distance = face_distances[best_match_index]

                if best_distance < 0.40:
                    name = "Mubashira"

            previous_face_locations.append((top, right, bottom, left))
            previous_face_names.append(name)

    # Draw results on every frame
    for (top, right, bottom, left), name in zip(previous_face_locations, previous_face_names):

        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        if name == "Mubashira":
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        cv2.putText(
            frame,
            name,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Real-Time Face Recognition", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()