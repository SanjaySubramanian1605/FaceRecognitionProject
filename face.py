# face_recognition.py
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
import cv2
from torch.nn.functional import cosine_similarity
from sklearn.datasets import fetch_lfw_people
import torchvision.transforms as transforms

# --------------------------
# 1️⃣ Setup device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# --------------------------
# 2️⃣ Initialize models
mtcnn = MTCNN(keep_all=True, device=device)
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# --------------------------
# 3️⃣ Load prebuilt LFW dataset
print("Downloading LFW dataset...")
lfw_dataset = fetch_lfw_people(min_faces_per_person=20, resize=0.5)
print("Number of images:", lfw_dataset.images.shape[0])
print("Number of people:", len(lfw_dataset.target_names))

# Transform for facenet
transform = transforms.Compose([
    transforms.Resize((160,160)),
    transforms.ToTensor()
])

# Prepare embeddings for known faces
known_faces = {}
num_people_to_use = 5  # First 5 people from LFW
for i, name in enumerate(lfw_dataset.target_names[:num_people_to_use]):
    # Take first image of each person as reference
    imgs_array = lfw_dataset.images[lfw_dataset.target == i]
    if len(imgs_array) == 0:
        continue
    img_array = imgs_array[0]
    img = Image.fromarray(img_array).convert('RGB')
    
    face_tensor = mtcnn(img)
    if face_tensor is not None:
        if face_tensor.ndim == 4:
            face_tensor = face_tensor[0]
        embedding = model(face_tensor.unsqueeze(0).to(device))
        known_faces[name] = embedding
        print(f"{name} loaded successfully")
    else:
        print(f"No face detected for {name}")

# --------------------------
# 4️⃣ Function to recognize face
def recognize_face(face_img):
    try:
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

        # Threshold to avoid misclassification
        if max_sim < 0.6:
            identity = "Unknown"
        return identity

    except Exception as e:
        print("Error recognizing face:", e)
        return "Error"

# --------------------------
# 5️⃣ Real-time webcam recognition
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    try:
        boxes, _ = mtcnn.detect(img)
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                face_crop = img.crop((x1, y1, x2, y2))
                name = recognize_face(face_crop)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, name, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    except Exception as e:
        print("Error detecting face:", e)

    cv2.imshow('Face Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
