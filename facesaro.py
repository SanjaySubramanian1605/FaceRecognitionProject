# face_recognition.py
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
import cv2
from torch.nn.functional import cosine_similarity

# --------------------------
# 1️⃣ Setup device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# --------------------------
# 2️⃣ Initialize models
mtcnn = MTCNN(keep_all=True, device=device)  # Face detector
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)  # Pretrained recognition

# --------------------------
# 3️⃣ Load reference faces
known_faces = {}
names = ['SanjayNew','Saro','Takshak']  # Replace with your reference image names

for name in names:
    try:
        img = Image.open(f'reference_images/{name}.jpg').convert('RGB')
        face_tensor = mtcnn(img)  # Detect face
        if face_tensor is not None:
            # If batch dimension exists, take first face
            if face_tensor.ndim == 4:
                face_tensor = face_tensor[0]
            embedding = model(face_tensor.unsqueeze(0).to(device))
            known_faces[name] = embedding
            print(f"{name} loaded successfully")
        else:
            print(f"No face detected for {name}")
    except Exception as e:
        print(f"Error loading {name}: {e}")

# --------------------------
# 4️⃣ Function to recognize face
def recognize_face(face_img):
    face_tensor = mtcnn(face_img)
    if face_tensor is None:
        return "No face detected"

    if face_tensor.ndim == 4:
        face_tensor = face_tensor[0]

    embedding = model(face_tensor.unsqueeze(0).to(device))

    max_sim = -1
    identity = "Unknown"
    for name, known_emb in known_faces.items():
        sim = cosine_similarity(embedding, known_emb)
        if sim > max_sim:
            max_sim = sim
            identity = name
    return identity

# --------------------------
# 5️⃣ Real-time webcam recognition
cap = cv2.VideoCapture(0)  # Open default webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to PIL image
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # Detect faces
    boxes, _ = mtcnn.detect(img)
    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            face_crop = img.crop((x1, y1, x2, y2))
            name = recognize_face(face_crop)

            # Draw rectangle and name
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, name, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow('Face Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to exit
        break

cap.release()
cv2.destroyAllWindows()
