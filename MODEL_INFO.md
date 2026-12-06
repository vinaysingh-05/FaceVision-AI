# FaceVision AI — Complete Project Explanation
This explanation combines your current conversation and the uploaded December 6 conversation. It covers the project from dataset preparation to deep learning, training experiments, evaluation, model selection, and FastAPI backend development.

Frontend development is intentionally excluded.

---

# 1. Project Overview
**Project Name:** FaceVision AI
**Tagline:** One Face. Three Predictions. Powered by Deep Learning.

FaceVision AI is a computer vision and deep learning project that takes a facial image as input and predicts three attributes:

1. Age Estimation
2. Gender Classification
3. Ethnicity Classification
The project uses a pretrained ResNet50 architecture with Multi-Task Learning (MTL).

### Main objective
Instead of training three separate models, you built one shared deep learning model that extracts facial features and uses three different output heads to make predictions.

### Technology stack

Category | Technology

Programming | Python

Deep Learning | TensorFlow, Keras

Computer Vision | OpenCV

Dataset | UTKFace

Data Processing | NumPy, Pandas

Visualization | Matplotlib, Seaborn

Machine Learning | Scikit-learn

Model Architecture | ResNet50

Model Format | `.keras`

Backend | FastAPI

Model Hosting | Hugging Face Hub

Training Environment | Kaggle Notebooks

Deployment | Docker / Cloud hosting

---

# 2. Dataset — UTKFace
You selected the **UTKFace dataset** for training.

It is a facial image dataset containing age, gender and ethnicity annotations.

Dataset information from your notebook:

Attribute | Details

Dataset | UTKFace

Original unique images | Approximately 23,708

Image type | Facial images

Age range | 0–116

Gender classes | 2

Ethnicity classes | 5

### Filename structure
UTKFace filenames generally follow this structure:

```
[age]_[gender]_[ethnicity]_[timestamp].jpg
```

Example:

```
25_0_3_201701171423.jpg
```

Interpretation:

- `25` → Age
- `0` → Gender label
- `3` → Ethnicity label
- Remaining value → Timestamp

### Label mapping
Gender:

Label | Class

0 | Male

1 | Female

Ethnicity:

Label | Class

0 | White

1 | Black

2 | Asian

3 | Indian

4 | Others

These mappings should be checked against the actual dataset annotation convention.

### Dataset loading
You used:

- `glob` to locate images.
- `os.path.basename()` to extract filenames.
- `split("_")` to extract labels.
- Pandas DataFrame to organize image paths and labels.
Conceptually:

image_path | age | gender | ethnicity

image1.jpg | 25 | 0 | 3

image2.jpg | 32 | 1 | 1

image3.jpg | 18 | 0 | 2

### Important dataset issue you discovered
The Kaggle dataset contained multiple folders, including:

- `UTKFace`
- `utkface_aligned_cropped`
- `crop_part1`
The earlier notebook scanned multiple folders and potentially loaded duplicate images.

You corrected this by selecting images from the main `UTKFace` folder.

This is important because duplicate images across training and validation datasets can cause **data leakage**, producing misleadingly high validation performance.

---

# 3. Data Preprocessing
Your model requires a fixed image input size.

You configured:

Parameter | Value

Image width | 224

Image height | 224

Channels | 3

Input shape | `(224, 224, 3)`

Image format | RGB

Image dtype | Float32

### ResNet50 preprocessing
You used:

```
from tensorflow.keras.applications.resnet50 import preprocess_input
```

Why?

ResNet50 was pretrained on ImageNet. Its preprocessing function converts image values into the format expected by its pretrained weights.

Important:

**Do not apply `/255.0` normalization together with ResNet50 `preprocess_input`.**

Use the preprocessing method consistently during training and inference.

### Data types

Output | Data type

Age | float32

Gender | float32

Ethnicity | int32

---

# 4. Dataset Splitting
You experimented with two training configurations.

## Version 1 — Reduced Dataset
Initially, you reduced the dataset to 12,000 images to speed up training.

Dataset | Images | Percentage

Training | 9,600 | 80%

Validation | 1,200 | 10%

Testing | 1,200 | 10%

Total | 12,000 | 100%

You removed augmentation to reduce training overhead.

## Version 2 — Full Dataset
Later, you moved to the complete unique dataset.

Dataset | Images | Percentage

Training | ~18,966 | 80%

Validation | ~2,371 | 10%

Testing | ~2,371 | 10%

Total | ~23,708 | 100%

You used:

```
train_test_split()
```

With:

- `test_size=0.2`
- `random_state=42`
- Stratification based on gender and ethnicity.
The intention was to maintain class proportions across the splits.

**Technical point to verify:** Scikit-learn's `stratify` expects a one-dimensional target in standard `train_test_split` usage. Your two-column DataFrame stratification should be checked against the actual execution code. A combined gender-ethnicity label can be used instead.

Also, verify that duplicate and near-duplicate images do not cross splits.

---

# 5. Data Augmentation
You experimented with two approaches.

### Version 1: No Augmentation
You initially removed data augmentation because it was increasing training time.

The generator used:

```
datagen = ImageDataGenerator(    preprocessing_function=preprocess_input)
```

This only preprocesses the images.

### Version 2: GPU-Based Augmentation
Later, you introduced augmentation layers directly into the Keras model.

Your augmentation configuration:

```
data_augmentation = tf.keras.Sequential([    RandomFlip("horizontal"),    RandomRotation(0.05),    RandomZoom(0.08),    RandomContrast(0.1)])
```

Purpose:

Technique | Purpose

RandomFlip | Horizontal face variations

RandomRotation | Slight changes in face orientation

RandomZoom | Different face distances

RandomContrast | Different contrast conditions

These layers are active during training and normally inactive during inference.

**Important:** GPU-based augmentation is not automatically zero-cost or guaranteed to be faster. It still consumes computation. Also, excessive contrast changes can affect ethnicity-related image cues.

Your second version used augmentation to improve generalization rather than relying on unaugmented training images.

---

# 6. Model Architecture — ResNet50 Multi-Task Learning
This is the central part of FaceVision AI.

You selected ResNet50 pretrained on ImageNet.

### Why ResNet50?
ResNet50 is a Convolutional Neural Network (CNN).

It uses residual connections to help train deeper neural networks.

It can extract visual features such as:

- Facial edges
- Shapes
- Textures
- Eyes and nose patterns
- Facial structures
You reused pretrained ImageNet weights instead of training the entire CNN from scratch.

### Your original architecture

```
              Input Image
              224×224×3
                   |
                   ↓
             ResNet50
          ImageNet Weights
           include_top=False
                   |
                   ↓
           Feature Extraction
                   |
                   ↓
       Global Average Pooling
                   |
                   ↓
             Dense (512)
              ReLU
                   |
                   ↓
             Dropout (0.3)
                   |
          Shared Features
                   |
          ┌────────┼────────┐
          ↓        ↓        ↓
         Age     Gender  Ethnicity
          |        |        |
       Dense(1) Dense(1) Dense(5)
          |        |        |
       Linear   Sigmoid  Softmax
          |        |        |
          ↓        ↓        ↓
         Age     Gender  Ethnicity
```

### Architecture components

Component | Purpose

ResNet50 | Extract facial features

`include_top=False` | Remove original ImageNet classification head

GlobalAveragePooling2D | Reduce feature dimensions

Dense(512) | Learn shared facial representation

ReLU | Introduce non-linearity

Dropout(0.3) | Reduce overfitting

Three output heads | Predict three separate tasks

### Why Global Average Pooling?
ResNet50 produces a feature map of approximately:

```
7 × 7 × 2048
```

Global Average Pooling converts it into:

```
2048 features
```

This reduces the number of parameters compared with Flatten followed by a large Dense layer.

---

# 7. Three Output Heads
You implemented three different prediction tasks.

Task | Problem Type | Output | Activation

Age | Regression | 1 neuron | Linear

Gender | Binary Classification | 1 neuron | Sigmoid

Ethnicity | Multiclass Classification | 5 neurons | Softmax

### Age Estimation

```
age_output = Dense(    1,    activation='linear',    name='age')(x)
```

Age is a continuous numerical value.

Example:

```
Predicted Age: 24.7
```

### Gender Classification

```
gender_output = Dense(    1,    activation='sigmoid',    name='gender')(x)
```

Sigmoid generates a probability between 0 and 1.

Example:

```
0.85 → Female
0.15 → Male
```

The final label depends on the decision threshold.

### Ethnicity Classification

```
ethnicity_output = Dense(    5,    activation='softmax',    name='ethnicity')(x)
```

Softmax generates five class probabilities.

Example:

```
White:  0.10
Black:  0.05
Asian:  0.15
Indian: 0.65
Others: 0.05
```

Predicted class: Indian.

---

# 8. Model Compilation and Loss Functions
Your original model used:

Task | Loss Function

Age | MAE

Gender | Binary Crossentropy

Ethnicity | Sparse Categorical Crossentropy

Optimizer:

```
Adam(learning_rate=0.001)
```

### What is Multi-Task Learning?
Multi-Task Learning means training one model to perform multiple related tasks simultaneously.

Your model shares the ResNet50 feature extractor but has separate output heads.

The total loss is calculated from the individual task losses.

Initially, you used:

```
loss_weights = {    'age': 1.0,    'gender': 1.0,    'ethnicity': 1.0}
```

Later, you experimented with:

```
loss_weights = {    'age': 0.15,    'gender': 1.5,    'ethnicity': 1.5}
```

You also changed age loss to:

```
tf.keras.losses.Huber(delta=5.0)
```

### Why did you change the loss?
You observed that age loss was numerically much larger than gender and ethnicity losses.

You experimented with loss weighting to change the contribution of each task.

However, one important correction: **loss values alone do not tell you how much gradient each task contributes.** Actual gradient magnitudes and training behavior matter. Loss weights should be validated experimentally, not assumed to equalize gradients.

---

# 9. Training Strategy
You used two main training stages in Version 2.

## Stage 1 — Feature Extraction
Initially:

```
base_model.trainable = False
```

This freezes the pretrained ResNet50 backbone.

Only the newly added layers and prediction heads are trained.

Advantages:

- Faster training than full-network training.
- Preserves pretrained ImageNet features.
- Requires fewer trainable parameters.
- Useful for establishing a baseline.

## Stage 2 — Fine-Tuning
You then loaded the best Stage 1 checkpoint.

```
resnet_layer = best_v2.get_layer('resnet50')resnet_layer.trainable = True
```

You unfroze the last 40 layers:

```
for layer in resnet_layer.layers[:-40]:    layer.trainable = False
```

You also froze Batch Normalization layers:

```
for layer in resnet_layer.layers:    if isinstance(layer, tf.keras.layers.BatchNormalization):        layer.trainable = False
```

Then you used a smaller learning rate:

```
Adam(learning_rate=2e-5)
```

Why?

The pretrained network already knows how to extract visual features. Fine-tuning lets selected layers adapt those features to facial images without aggressively changing the pretrained weights.

### Training callbacks
You used:

Callback | Purpose

EarlyStopping | Stop when validation performance stops improving

ModelCheckpoint | Save the best validation checkpoint

ReduceLROnPlateau | Reduce learning rate when validation loss plateaus

Your checkpoint filenames included:

```
facevision_v2_stage1.keras
facevision_v2_final.keras
```

The final filename was intended to store the best Stage 2 model.

---

# 10. Training Results — Version 1
Your first version used:

- 12,000 images.
- No augmentation.
- ResNet50.
- Feature extraction followed by fine-tuning.

### Feature Extraction: Test Results

Metric | Result

Age MAE | 7.26 years

Age RMSE | 10.31 years

Age R² | 0.7315

Gender Accuracy | 88%

Ethnicity Accuracy | 76%

### Fine-Tuning: Test Results

Metric | Result

Age MAE | 6.82 years

Age RMSE | 9.56 years

Age R² | 0.7690

Gender Accuracy | 89%

Ethnicity Accuracy | 76%

### What improved?

- Age MAE decreased by approximately 6.06%.
- Age RMSE decreased by approximately 7.27%.
- R² increased from 0.7315 to 0.7690.
- Gender accuracy increased by 1 percentage point.
- Ethnicity accuracy remained approximately the same.
Fine-tuning improved the overall age estimation performance.

However, ethnicity classification still had a weak minority class.

For example:

Ethnicity | F1-score

White | 0.84

Black | 0.80

Asian | 0.75

Indian | 0.65

Others | 0.17

This showed that overall accuracy alone was not enough to understand model performance.

---

# 11. Version 2 — Improved Training Pipeline
You then introduced a more advanced training setup.

### Improvements

Component | Version 1 | Version 2

Dataset | 12,000 | ~23,708

Augmentation | None | GPU-side Keras layers

Age loss | MAE | Huber

Loss weights | 1.0 each | 0.15, 1.5, 1.5

Shared layers | Dense 512 + Dropout | Dense 512 + BatchNorm + Dropout

Task-specific branches | Direct heads | Dense 128 branches

Training | Feature extraction + fine-tuning | Two-stage training

Fine-tuning | Last 30 layers | Last 40 layers

### Updated architecture

```
              Input Image
              224×224×3
                   |
                   ↓
           GPU Augmentation
                   |
                   ↓
             ResNet50
          ImageNet Weights
                   |
                   ↓
       Global Average Pooling
                   |
                   ↓
             Dense (512)
                   |
                   ↓
          BatchNormalization
                   |
                   ↓
             Dropout (0.35)
                   |
          Shared Features
                   |
          ┌────────┼────────┐
          ↓        ↓        ↓
      Dense(128) Dense(128) Dense(128)
          |        |        |
       Dense(1) Dense(1) Dense(5)
          |        |        |
       Linear   Sigmoid  Softmax
          |        |        |
          ↓        ↓        ↓
         Age     Gender  Ethnicity
```

This was a more advanced Multi-Task Learning architecture than your original model.

---

# 12. Version 2 — Training Results

## Stage 1: Feature Extraction
Your Stage 1 training showed:

- Validation Age MAE reached approximately 7.49 years.
- Validation gender accuracy fluctuated.
- Validation ethnicity accuracy reached approximately 65%.
The model had access to more data, but its classification performance was not automatically better.

## Stage 2: Fine-Tuning
Your best reported Stage 2 validation results were around Epoch 10.

Metric | Stage 1 | Stage 2

Age MAE | 7.4946 | 6.3276

Total validation loss | 6.0698 | 5.0543

Ethnicity accuracy | 64.51% | 71.27%

Gender accuracy | Variable | 84.88% at Epoch 10

The Stage 2 model improved validation age MAE by approximately 15.57% relative to the Stage 1 best reported value.

## Final Version 2 Test Results
You evaluated the model on 2,371 unseen test images.

Metric | Test Result

Age MAE | 6.46 years

Age RMSE | 9.22 years

Age R² | 0.7788

Gender Accuracy | 86%

Ethnicity Accuracy | 72%

### Gender classification

Class | Precision | Recall | F1-score

Male | 0.81 | 0.96 | 0.88

Female | 0.95 | 0.76 | 0.84

The model had different recall values for male and female predictions.

### Ethnicity classification

Class | Precision | Recall | F1-score

White | 0.78 | 0.88 | 0.82

Black | 0.77 | 0.63 | 0.70

Asian | 0.76 | 0.65 | 0.70

Indian | 0.53 | 0.74 | 0.62

Others | 0.71 | 0.07 | 0.13

The main weakness was the Others class, with only 0.07 recall.

This is an important finding: the model often failed to recognize that class despite its overall accuracy being 72%.

---

# 13. Version 1 vs Version 2 — Which Is Better?
Here is the comparison from your recorded test results.

Metric | Version 1 | Version 2

Training images | 12,000 | ~23,708

Age MAE | 6.82 | 6.46

Age RMSE | 9.56 | 9.22

Age R² | 0.7690 | 0.7788

Gender accuracy | 89% | 86%

Ethnicity accuracy | 76% | 72%

### My assessment
Version 2 is the stronger candidate for further development because it achieved better age estimation results and used the full dataset with augmentation.

But do not interpret it as universally better:

- Version 1 had higher gender accuracy.
- Version 1 had higher ethnicity accuracy.
- Version 2 had better age metrics.
- Version 2 still had a serious Others-class recall problem.
The models were also evaluated on test sets of different sizes, so the comparison is informative but not a perfectly controlled experiment.

**Your selected model:** `facevision_v2_final.keras`

That is the model you chose for the API development stage.

---

# 14. Real-World Image Testing
After training, you moved beyond the dataset and started testing real facial images.

You experimented with:

1. Images from the test dataset.
2. Custom uploaded images.
3. Images downloaded from Google/Wikimedia using URLs.
4. Automatic face detection and cropping.

### Why face detection is necessary
UTKFace primarily contains cropped facial images.

A normal photograph may contain:

- Background
- Shoulders
- Body
- Multiple people
- Different face positions
Passing the entire photograph directly to the model can create a distribution mismatch.

Your proposed processing pipeline:

```
Original Image
      |
      ↓
OpenCV Face Detection
      |
      ↓
Select Largest Face
      |
      ↓
Add 15% Padding
      |
      ↓
Crop Face
      |
      ↓
Resize to 224×224
      |
      ↓
ResNet50 Preprocessing
      |
      ↓
Model Prediction
      |
      ↓
Age + Gender + Ethnicity
```

### Face detection method
You initially used OpenCV Haar Cascade:

```
cv2.CascadeClassifier(    cv2.data.haarcascades +    "haarcascade_frontalface_default.xml")
```

It can detect frontal faces, but has limitations with:

- Side profiles
- Poor lighting
- Occlusion
- Unusual angles
- Small faces
MediaPipe or YuNet can be evaluated as alternative detectors later.

**Important:** If no face is detected, the API should ideally return an error rather than silently treating the entire photograph as a face crop. Your earlier code sometimes used the full image as a fallback.

---

# 15. Model Export and Saving
After selecting Version 2, you worked on saving the trained model.

Your selected artifact:

```
facevision_v2_final.keras
```

The Keras format stores the model architecture and weights.

You also discussed creating a differently named copy:

```
final_model.save("facevision_v2.keras")
```

But keep the filenames clear. Do not confuse the earlier v1 fine-tuned model with the final v2 model.

### Model verification
Before using the model in the backend, verify:

- Model loads successfully.
- Input shape is `(None, 224, 224, 3)`.
- Three outputs are present.
- Age output shape is `(None, 1)`.
- Gender output shape is `(None, 1)`.
- Ethnicity output shape is `(None, 5)`.
The API must use the exact preprocessing and output mappings used by the selected model.

---

# 16. FastAPI Backend Development
You then started converting your notebook model into a backend API.

The goal is to make the trained model accessible through HTTP endpoints.

### Backend architecture

```
User Image / Video / Webcam Frame
                |
                ↓
            FastAPI
                |
                ↓
        Input Validation
                |
                ↓
        Face Detection
                |
                ↓
        Face Cropping
                |
                ↓
       Image Preprocessing
                |
                ↓
       ResNet50 Model
                |
                ↓
        Three Predictions
                |
                ↓
          JSON Response
```

### Why FastAPI?
FastAPI provides:

- HTTP endpoints.
- File uploads.
- Request validation.
- Automatic API documentation.
- Async request handling.
- WebSocket support.

### Your planned API endpoints

Endpoint | Method | Purpose

`/` | GET | API home/status

`/health` or `/healthz` | GET | Check API/model status

`/model-info` | GET | Model architecture information

`/predict` | POST | Single image prediction

`/predict-video` | POST | Video upload prediction

`/predict-live` | POST | Webcam frame prediction

`/ws/live` | WebSocket | Continuous live frame prediction

Some of these endpoints were proposed in different code versions. They should not all be considered implemented and tested yet.

---

# 17. Single Image Prediction API
Your `/predict` endpoint is designed to accept an image.

### Processing

1. Receive uploaded image.
2. Validate image format.
3. Check file size and dimensions.
4. Convert image to RGB.
5. Detect and crop the face.
6. Resize to 224 × 224.
7. Apply ResNet50 preprocessing.
8. Run model inference.
9. Decode the three predictions.
10. Return JSON.
Example response structure:

```
{
  "face_detected": true,
  "predictions": {
    "age": 24,
    "gender": {
      "label": "Male",
      "confidence": 0.91
    },
    "ethnicity": {
      "label": "Indian",
      "confidence": 0.82
    }
  }
}
```

These numbers are illustrative, not actual predictions from your model.

### Prediction decoding
Age:

```
pred_age = int(round(float(age_pred[0][0])))
```

Gender:

```
gender_prob = float(gender_pred[0][0])
```

Ethnicity:

```
eth_idx = int(np.argmax(eth_pred[0]))
```

The ethnicity output uses `argmax` to select the highest-probability class.

---

# 18. Video Prediction
You wanted the model to accept a video instead of only a photograph.

Your existing trained model can be reused. You do not need to retrain it for video input.

### Processing pipeline

```
Uploaded Video
      |
      ↓
OpenCV VideoCapture
      |
      ↓
Extract Frames
      |
      ↓
Face Detection
      |
      ↓
Face Cropping
      |
      ↓
224×224 Preprocessing
      |
      ↓
ResNet50 Model
      |
      ↓
Age / Gender / Ethnicity
      |
      ↓
Frame-wise Results
```

You proposed sampling selected frames rather than predicting every frame.

For example, one frame every few hundred milliseconds can reduce processing time.

Possible outputs:

- Faces detected per frame.
- Age estimate.
- Gender estimate.
- Ethnicity estimate.
- Frame timestamp.
- Bounding box coordinates.
The API can return frame-wise JSON results or create a processed video with visual annotations.

This functionality still needs implementation and testing against actual video files.

---

# 19. Live Webcam Prediction
You also planned live webcam support.

The trained model can be reused for webcam frames.

### Processing pipeline

```
Webcam
  |
  ↓
Capture Frame
  |
  ↓
Face Detection
  |
  ↓
Face Crop
  |
  ↓
Resize 224×224
  |
  ↓
ResNet50 Preprocessing
  |
  ↓
Model Inference
  |
  ↓
Age + Gender + Ethnicity
```

### Proposed backend methods
**HTTP endpoint:**

```
POST /predict-live
```

Accepts an individual webcam frame.

**WebSocket endpoint:**

```
/ws/live
```

Accepts continuous image frames and sends back predictions and bounding boxes.

The WebSocket approach is more appropriate for continuous streaming than repeatedly opening separate HTTP requests.

Actual FPS will depend on:

- GPU/CPU hardware.
- Face detection speed.
- Image resolution.
- Model inference time.
- Network latency.
- Number of detected faces.
Do not assume real-time performance until benchmarked.

---

# 20. Hugging Face Model Hosting
The trained model is hosted on Hugging Face Hub.

The repository is:

`vinayk2005/FaceVision-AI`

The Hugging Face model filename is `facevision_model.keras`. The selected local notebook artifact is named `facevision_v2_final.keras`; the two files were verified to contain identical bytes.

### Why Hugging Face Hub?
It lets you store the large model file separately from your GitHub source code.

Your FastAPI backend can download the model when the application starts.

The backend downloads the model file with:

```
from huggingface_hub import hf_hub_download
```

Then it loads the downloaded Keras file:

```
model_path = hf_hub_download(
    repo_id="vinayk2005/FaceVision-AI",
    filename="facevision_model.keras",
)
model = tf.keras.models.load_model(model_path, compile=False)
```

For a private repository, you need an access token stored securely as an environment variable.

**Status:** The backend integration and model download were verified locally.

---

# 21. Backend Project Structure
Your backend can be organized as:

```
FaceVision-AI/
│
├── backend/
│   │
│   ├── app.py
│   ├── requirements.txt
│   ├── Dockerfile
│   │
│   ├── model/
│   │   └── facevision_v2_final.keras
│   │
│   ├── services/
│   │   ├── model_loader.py
│   │   ├── face_detection.py
│   │   ├── image_processing.py
│   │   └── prediction.py
│   │
│   └── utils/
│       └── validators.py
│
└── README.md
```

This is a recommended organization, not a verified copy of your current local directory.

### Main backend dependencies

```
fastapi
uvicorn
python-multipart
tensorflow
numpy
pillow
opencv-python-headless
huggingface-hub
```

For deployment, dependency versions must be tested together. Your earlier environment showed a version conflict:

- `huggingface-hub 2.6.0`
- `datasets` requiring `huggingface-hub <2.0`
- `tokenizers` requiring `huggingface-hub <2.0`
A compatible version should be pinned if those packages are used.

---

# 22. API Errors You Encountered
Your uploaded conversation also contains several development problems.

Error | Cause | Correct direction

`NameError: best_model is not defined` | Variable was not loaded in the current notebook session | Load saved checkpoint

`NameError: RandomFlip is not defined` | Augmentation layers were not imported | Import Keras augmentation layers

`Could not import module "main"` | Uvicorn module path did not match actual filename/location | Find the actual Python file and use its module path

`Could not import module "app"` | `app.py` was not in the current terminal directory or import path | Locate the file and run correct module path

Hugging Face dependency conflict | Incompatible package versions | Pin compatible dependencies

### Your Uvicorn issue
You ran:

```
uvicorn main:app --reload
```

But the actual file appeared to be named `app.py` or located in a subfolder.

If it is:

```
backend/app.py
```

Run from the project root:

```
uvicorn backend.app:app --reload
```

Or enter the backend directory:

```
cd backend
uvicorn app:app --reload
```

The actual path still needs confirmation.

---

# 23. AWS and GPU Training Experiments
You also explored alternative GPU training environments because your Google Colab GPU quota ran out.

### Platforms discussed

Platform | Purpose

Kaggle Notebooks | Model training

Google Colab | Initial training

Hugging Face | Model hosting and GPU jobs

AWS EC2 | Cloud GPU training

AWS SageMaker | Managed ML training

### Kaggle GPU
Your screenshot showed these session options:

- None
- GPU T4 x2
- TPU v5e-8
For your existing TensorFlow/Keras ResNet50 notebook, you selected:

**GPU T4 x2**

You need to use TensorFlow's distribution strategy if you want both GPUs to participate in training:

```
strategy = tf.distribute.MirroredStrategy()
```

Simply selecting two GPUs does not guarantee automatic multi-GPU training.

### AWS credits
Before using AWS credits for GPU training, confirm that the selected account plan and service are eligible. Do not assume credits cover EC2 GPU usage without checking the account's current billing terms.

### Hugging Face GPU
You also investigated free GPU access.

Important distinction:

- Hugging Face Hub stores models.
- Hugging Face Spaces hosts applications.
- Hugging Face Jobs runs remote compute workloads.
- ZeroGPU provides limited shared GPU access.
Free ZeroGPU access is not equivalent to an unlimited notebook GPU.

For your project, Kaggle GPU was the more straightforward training environment.

---

# 24. Project Status in the Supplied Snapshot
This table preserves the status recorded in the supplied notes. It predates the implementation updates listed under "Current Implementation Status" at the end of this file.

Component | Status

UTKFace dataset loading | Implemented

Filename label extraction | Implemented

Duplicate-folder correction | Implemented in revised code

Image preprocessing | Implemented

Train/validation/test split | Implemented

Original ResNet50 architecture | Implemented

Multi-Task Learning | Implemented

Version 1 feature extraction | Completed

Version 1 fine-tuning | Completed

Version 1 test evaluation | Completed

Version 2 full-data training | Completed

Version 2 GPU augmentation | Implemented

Version 2 fine-tuning | Completed

Version 2 test evaluation | Completed

Real-image testing code | Prepared

Version 2 model selection | Selected

Model export | Discussed/prepared

Single-image FastAPI | Code prepared

Hugging Face model loading | Proposed

Video prediction API | Proposed

Live webcam API | Proposed

WebSocket streaming | Proposed

Backend local verification | Not confirmed

Cloud backend deployment | Pending

---

# 25. What Needs Improvement?
Your project is functional as a deep learning experiment, but several weaknesses remain.

### 1. Ethnicity classification
The Others class recall is only 7% in the Version 2 test results.

This means the model misses most examples from that class.

Possible improvements:

- Class-weighted training.
- Focal Loss.
- Better minority-class sampling.
- More representative data.
- Per-class precision/recall analysis.
Do not simply remove the Others class to inflate overall accuracy.

### 2. Gender classification
Your Version 2 model showed:

- Male recall: 96%.
- Female recall: 76%.
The model is biased toward predicting Male.

You experimented with changing the gender threshold from 0.50 to 0.38.

But the proposed threshold needs to be calibrated on validation data, not optimized using the test set. Otherwise, the reported test accuracy becomes biased.

### 3. Age estimation
Your best Version 2 test MAE was 6.46 years.

Possible improvements:

- More age-balanced training samples.
- Huber loss experiments.
- Better age-group evaluation.
- Carefully controlled fine-tuning.
- Additional representative facial data.

### 4. Face detection
Haar Cascade is a baseline detector.

For a more reliable system, compare it with MediaPipe or YuNet on your own test images and videos.

### 5. API reliability
Before deployment, test:

- Corrupted images.
- Unsupported file formats.
- No-face images.
- Multiple-face images.
- Large uploads.
- Invalid videos.
- WebSocket disconnects.
- Model loading failures.

### 6. Responsible use
Age, gender and ethnicity outputs are estimates based on dataset labels, not verified facts about a person.

The model can be biased by dataset composition, image quality, lighting and demographic representation.

Do not present its ethnicity predictions as objectively established identity.

---

# 26. Final Project Workflow
Here is the complete technical workflow of FaceVision AI:

```
                 UTKFace Dataset
                        |
                        ↓
                Dataset Loading
                        |
                        ↓
                Label Extraction
                        |
                        ↓
                Duplicate Checking
                        |
                        ↓
                Image Preprocessing
                  224×224×3
                        |
                        ↓
              Train / Val / Test Split
                        |
                        ↓
                Data Augmentation
                        |
                        ↓
                ResNet50 Backbone
                 ImageNet Weights
                        |
                        ↓
              Global Average Pooling
                        |
                        ↓
                 Shared Dense Layers
                        |
                        ↓
               Multi-Task Learning
                        |
              ┌─────────┼─────────┐
              ↓         ↓         ↓
             Age      Gender   Ethnicity
              |         |         |
              └─────────┼─────────┘
                        |
                        ↓
              Feature Extraction
                        |
                        ↓
                 Fine-Tuning
                        |
                        ↓
                Model Evaluation
                        |
                        ↓
               facevision_v2_final.keras
                        |
                        ↓
                Hugging Face Hub
                        |
                        ↓
                  FastAPI Backend
                        |
              ┌─────────┼─────────┐
              ↓         ↓         ↓
            Image     Video    Live Webcam
           Prediction Prediction Prediction
```

---

# Current Implementation Status (December 7, 2026)

- The backend loads `facevision_v2_lite.tflite` from `vinayk2005/FaceVision-AI` during FastAPI startup using LiteRT. The original `.keras` model remains unchanged.
- The `/predict` preprocessing follows the notebook pipeline: EXIF correction, largest-face detection and crop with 15% padding, resize to 224 × 224, and NumPy Caffe-style ResNet50 preprocessing.
- The image, video, live-frame, and WebSocket API routes are implemented in `backend/app.py`.
- Video/live inference uses the LiteRT interpreter and serializes access to its shared interpreter instance.
- Root deployment files include `Dockerfile`, `docker-compose.yml`, `render.yaml`, `requirements.txt`, and `.dockerignore`. Render is configured for Docker and the `/health` endpoint; the cloud service has not been deployed.
- `render.yaml` targets Render Free. A local Docker test under a 512 MiB limit loaded the model and completed one `/predict` request; this is not a measurement from Render itself.
- LiteRT predictions may differ numerically from the original Keras model. A one-image smoke test preserved gender and ethnicity classes, but rounded age and confidence values differed; no accuracy-equivalence claim is made.
- The Hugging Face model repository declares the MIT license. The root `LICENSE` file contains the MIT terms.
- Metrics in the training sections describe the recorded notebook evaluation; they are not a guarantee of accuracy on every image or population.