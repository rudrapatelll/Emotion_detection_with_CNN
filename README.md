# Real-Time Emotion Detection with CNN

A deep learning project that detects and classifies human emotions in real-time using Convolutional Neural Networks (CNN) and OpenCV. The system can identify 7 different emotions from facial expressions using a webcam or video input.

## Features

- **7 Emotion Classifications**: Angry, Disgusted, Fearful, Happy, Neutral, Sad, Surprised
- **Real-Time Detection**: Live webcam feed processing with bounding boxes
- **Deep CNN Architecture**: Multi-layer convolutional neural network optimized for emotion recognition
- **FER2013 Dataset**: Trained on 35,887 grayscale 48x48 face images
- **Model Evaluation Tools**: Confusion matrix and detailed classification reports
- **Easy to Use**: Simple Python scripts for training, testing, and evaluation

## Model Architecture

```
Sequential CNN Model:
├── Conv2D (32 filters, 3x3) + ReLU
├── Conv2D (64 filters, 3x3) + ReLU
├── MaxPooling2D (2x2)
├── Dropout (0.25)
├── Conv2D (128 filters, 3x3) + ReLU
├── MaxPooling2D (2x2)
├── Conv2D (128 filters, 3x3) + ReLU
├── MaxPooling2D (2x2)
├── Dropout (0.25)
├── Flatten
├── Dense (1024) + ReLU
├── Dropout (0.5)
└── Dense (7) + Softmax
```

- **Input**: 48x48 grayscale images  
- **Output**: 7-class probability distribution  
- **Total Parameters**: ~3.5 Million

## Prerequisites

### System Requirements

- Python 3.7 or higher
- Webcam (for real time detection)
- Minimum 8GB RAM (16GB recommended for training)
- 2GB free disk space
- GPU recommended for faster training (optional)

### Required Libraries

Install all dependencies at once:

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install numpy
pip install opencv-python
pip install keras
pip install tensorflow
pip install pillow
pip install matplotlib
pip install scikit-learn
```

## Project Structure

```
Emotion_detection_with_CNN/
│
├── data/
│   ├── train/              # Training images (28,709 images)
│   │   ├── angry/
│   │   ├── disgusted/
│   │   ├── fearful/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sad/
│   │   └── surprised/
│   └── test/               # Testing images (7,178 images)
│       └── (same structure)
│
├── model/
│   ├── emotion_model.json  # Model architecture
│   └── emotion_model.h5    # Trained weights
│
├── haarcascades/
│   └── haarcascade_frontalface_default.xml
│
├── TrainEmotionDetector.py       # Training script
├── TestEmotionDetector.py        # Real-time detection
├── EvaluateEmotionDetector.py    # Model evaluation
├── requirements.txt              # Dependencies
└── README.md
```

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Emotion_detection_with_CNN.git
cd Emotion_detection_with_CNN
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv emotion_env

# Activate it
# On Windows:
emotion_env\Scripts\activate

# On Mac/Linux:
source emotion_env/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the FER2013 Dataset

**IMPORTANT**: The dataset is NOT included in this repository due to its large size (over 300MB).

1. Go to Kaggle: https://www.kaggle.com/msambare/fer2013
2. Sign in to Kaggle (create a free account if needed)
3. Click the "Download" button to download the dataset
4. Extract the downloaded ZIP file
5. Place the extracted folders in the `data/` directory of this project

Your `data/` folder should look like this:

```
data/
├── train/
│   ├── angry/
│   ├── disgusted/
│   ├── fearful/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprised/
└── test/
    └── (same 7 emotion folders)
```

### Step 5: Download Haar Cascade File

```bash
# Create haarcascades directory
mkdir haarcascades

# Download the face detection classifier
# On Mac/Linux:
wget https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml -P haarcascades/

# On Windows (PowerShell):
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml" -OutFile "haarcascades/haarcascade_frontalface_default.xml"
```

Alternatively, download manually from: https://github.com/opencv/opencv/tree/master/data/haarcascades

## Usage

### Train Emotion Detector

Train the model with all face expression images in the FER2013 Dataset:

```bash
python TrainEmotionDetector.py
```

**Training Details:**

- **Time Required**: 3-5 hours on CPU (i7, 16GB RAM) or ~1 hour on GPU
- **Epochs**: 50
- **Batch Size**: 64
- **Optimizer**: Adam (learning_rate=0.0001)
- **Output**: Creates `emotion_model.json` and `emotion_model.h5`

After training completes, you will find the trained model structure and weights stored in your project directory:
- `emotion_model.json`
- `emotion_model.h5`

Copy these two files and create a `model` folder in your project directory, then paste them inside:

```bash
# Create model directory and move files
mkdir model
mv emotion_model.json model/
mv emotion_model.h5 model/
```

**Quick Training Option**: To reduce training time, edit `TrainEmotionDetector.py` and change `epochs=50` to `epochs=10` (faster but less accurate).

### Run Emotion Detection Test

Test the model with real-time webcam detection:

```bash
python TestEmotionDetector.py
```

**Controls:**
- Press `q` to quit the application

**Features:**
- Detects multiple faces simultaneously
- Shows emotion label above each detected face
- Real-time processing at approximately 20-30 FPS

#### Using with Video File

Edit line 17 in `TestEmotionDetector.py`:

```python
# Change from:
cap = cv2.VideoCapture(0)

# To:
cap = cv2.VideoCapture("path/to/your/video.mp4")
```

### Evaluate Model Performance

Run the evaluation script to see detailed performance metrics:

```bash
python EvaluateEmotionDetector.py
```

This will display:
- **Confusion Matrix**: Visual representation of prediction accuracy
- **Classification Report**: Precision, recall, F1-score for each emotion
- **Overall Accuracy**: Model performance metrics

## Expected Results

The model typically achieves:

- **Training Accuracy**: 65-70%
- **Validation Accuracy**: 60-65%
- **Best Performance**: Happy and Surprised emotions
- **Challenging**: Disgusted emotion (due to limited training data)

## Troubleshooting

### Common Issues

#### Issue 1: "No module named 'keras'" or similar

```bash
pip install keras tensorflow opencv-python
```

#### Issue 2: "Cannot find data/train directory"

- Ensure the FER2013 dataset is properly extracted in the `data/` folder
- Check folder structure matches the one shown above

#### Issue 3: Webcam not working

- Verify webcam is connected and working
- Try changing camera index in `TestEmotionDetector.py`:

```python
cap = cv2.VideoCapture(0)  # Try 0, 1, or 2
```

#### Issue 4: Training takes too long

- This is normal for CPU training (3-5 hours)
- Reduce epochs from 50 to 10-20 for faster results
- Consider using Google Colab with free GPU

#### Issue 5: "haarcascade file not found"

- Make sure the file is downloaded in the `haarcascades/` folder
- Check the file path in `TestEmotionDetector.py` line 29

#### Issue 6: Shape mismatch error during training

Update the optimizer in `TrainEmotionDetector.py`:

```python
# Old (deprecated):
optimizer=Adam(lr=0.0001, decay=1e-6)

# New:
optimizer=Adam(learning_rate=0.0001)
```

## How It Works

1. **Face Detection**: Uses Haar Cascade classifier to detect faces in video frames
2. **Preprocessing**: Detected face region is converted to 48x48 grayscale image
3. **Emotion Prediction**: CNN model predicts emotion probabilities for each face
4. **Visualization**: Bounding box and emotion label are drawn on the original frame

## Technologies Used

- **Python**: Programming language
- **TensorFlow/Keras**: Deep learning framework
- **OpenCV**: Computer vision library for face detection and video processing
- **NumPy**: Numerical computing
- **Matplotlib**: Data visualization
- **scikit-learn**: Model evaluation metrics

## Dataset Information

**FER2013 Dataset**:
- 35,887 grayscale images of faces
- Image size: 48x48 pixels
- 7 emotion categories
- Split: 28,709 training images and 7,178 test images

**Citation**: 

```
Challenges in Representation Learning: A report on three machine learning contests.
I Goodfellow, D Erhan, PL Carrier, A Courville, M Mirza, B Hamner, W Cukierski, Y Tang, DH Lee, Y Zhou, C Ramaiah, F Feng, R Li
Neural Networks, 2013
```

## Contributing

Contributions are welcome! Here are some areas for improvement:

- Data augmentation techniques
- Transfer learning with pre-trained models
- Performance optimization for real-time processing
- Support for additional emotions
- Mobile app deployment
- Web interface

### How to Contribute

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- FER2013 dataset from Kaggle
- OpenCV library for Haar Cascade classifiers
- TensorFlow and Keras teams for the deep learning framework

## Contact

For questions, issues, or suggestions, please open an issue on GitHub.

## Future Improvements

- Add data augmentation to improve model accuracy
- Implement transfer learning using pre-trained models (VGG16, ResNet)
- Create a web interface using Flask or Streamlit
- Deploy model to mobile devices
- Add support for video file batch processing
- Implement emotion tracking over time