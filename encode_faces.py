import face_recognition
import os
import pickle

DATASET_PATH = "dataset"

known_face_encodings = []
known_face_names = []

# Loop through each person's folder
for person_name in os.listdir(DATASET_PATH):

    person_folder = os.path.join(DATASET_PATH, person_name)

    if not os.path.isdir(person_folder):
        continue

    # Loop through every image of that person
    for filename in os.listdir(person_folder):

        image_path = os.path.join(person_folder, filename)

        image = face_recognition.load_image_file(image_path)

        encodings = face_recognition.face_encodings(image)

        if len(encodings) == 0:
            print(f"No face found in {filename}")
            continue

        known_face_encodings.append(encodings[0])

        # Store the folder name as the person's name
        known_face_names.append(person_name)

data = {
    "encodings": known_face_encodings,
    "names": known_face_names
}

os.makedirs("encodings", exist_ok=True)

with open("encodings/faces.pkl", "wb") as file:
    pickle.dump(data, file)

print("Encoding completed successfully!")
print(f"Total images encoded: {len(known_face_names)}")