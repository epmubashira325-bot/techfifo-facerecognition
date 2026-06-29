import face_recognition
import cv2
import pickle
import numpy as np

# Load saved encodings
with open("encodings/faces.pkl", "rb") as file:
    data = pickle.load(file)

known_face_encodings = data["encodings"]

# Load test image
image = face_recognition.load_image_file("test_images/test2.jpg")
image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

# Detect faces
face_locations = face_recognition.face_locations(image)
face_encodings = face_recognition.face_encodings(image, face_locations)

for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):

    face_distances = face_recognition.face_distance(
        known_face_encodings,
        face_encoding
    )

    best_match_index = np.argmin(face_distances)
    best_distance = face_distances[best_match_index]

    # Convert distance to a simple confidence percentage
    confidence = max(0, (1 - best_distance)) * 100

    if best_distance < 0.40:
        name = f"Mubashira ({confidence:.1f}%)"
        color = (0, 255, 0)
    else:
        name = "Unknown"
        color = (0, 0, 255)

    cv2.rectangle(image_bgr, (left, top), (right, bottom), color, 2)

    cv2.putText(
        image_bgr,
        name,
        (left, top - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

cv2.imshow("Face Recognition", image_bgr)

cv2.waitKey(0)
cv2.destroyAllWindows()