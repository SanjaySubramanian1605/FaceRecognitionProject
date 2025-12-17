# Face Recognition Project

A Python-based face recognition system using deep learning with FaceNet and MTCNN for detecting and recognizing faces.

## 📋 Description

This project implements a face recognition system that can:
- Detect faces in images using MTCNN (Multi-task Cascaded Convolutional Networks)
- Generate face embeddings using pre-trained InceptionResnetV1 (FaceNet) model
- Compare faces using cosine similarity to identify known individuals
- Work with both custom reference images and LFW dataset

## 🚀 Features

- **Real-time Face Detection**: Uses MTCNN for accurate face detection
- **Face Recognition**: Identifies faces using pre-trained FaceNet model
- **GPU Support**: Automatically uses CUDA if available for faster processing
- **Multiple Implementations**: 
  - `facesaro.py`: Custom reference images based recognition
  - `face.py`: LFW dataset based recognition

## 📁 Project Structure

```
FaceRecognitionProject/
│
├── facesaro.py           # Main face recognition script (custom images)
├── face.py               # Face recognition with LFW dataset
├── reference_images/     # Folder containing reference face images
│   ├── SanjayNew.jpg
│   ├── Saro.jpg
│   └── Takshak.jpg
├── test_images/          # Folder for test images
└── README.md             # Project documentation
```

## 🛠️ Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Required Libraries

Install the required dependencies:

```bash
pip install torch torchvision
pip install facenet-pytorch
pip install opencv-python
pip install pillow
pip install scikit-learn
```

Or create a `requirements.txt` file with:
```
torch
torchvision
facenet-pytorch
opencv-python
pillow
scikit-learn
```

Then install:
```bash
pip install -r requirements.txt
```

## 💻 Usage

### Using Custom Reference Images (facesaro.py)

1. Add your reference images to the `reference_images/` folder
2. Update the `names` list in the script with your image names
3. Run the script:

```bash
python facesaro.py
```

### Using LFW Dataset (face.py)

This script automatically downloads and uses the Labeled Faces in the Wild dataset:

```bash
python face.py
```

## 📸 Adding Reference Images

1. Take clear, front-facing photos
2. Save them as `.jpg` files in the `reference_images/` folder
3. Name them descriptively (e.g., `John.jpg`, `Jane.jpg`)
4. Update the `names` list in `facesaro.py`

## ⚙️ How It Works

1. **Face Detection**: MTCNN detects faces in the input image
2. **Feature Extraction**: InceptionResnetV1 generates 512-dimensional embeddings
3. **Face Matching**: Cosine similarity compares embeddings with known faces
4. **Recognition**: Returns the name of the person with highest similarity (above threshold)

## 🎯 Model Details

- **Face Detection**: MTCNN (Multi-task Cascaded Convolutional Networks)
- **Face Recognition**: InceptionResnetV1 pre-trained on VGGFace2
- **Similarity Metric**: Cosine Similarity
- **Threshold**: Configurable (default ~0.6-0.7)

## 🔧 Configuration

You can adjust the following parameters:

- **Similarity Threshold**: Minimum similarity score to consider a match
- **Number of Faces**: Set `keep_all=True/False` in MTCNN
- **Device**: Automatically selects CUDA or CPU

## 📊 Performance

- Works on both CPU and GPU
- GPU significantly faster for batch processing
- Real-time capable on modern hardware

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements!

## 📝 License

This project is open source and available for educational purposes.

## 👤 Author

Sanjay

## 🙏 Acknowledgments

- FaceNet PyTorch implementation
- MTCNN for face detection
- VGGFace2 dataset for pre-training

## 📧 Contact

For questions or suggestions, feel free to open an issue!

---

**Note**: This project is for educational purposes. Ensure you have proper consent before using face recognition on individuals.
