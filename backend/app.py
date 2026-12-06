import io
import os
import tempfile
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Optional

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException, status, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

IMG_SIZE = 224
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_VIDEO_SIZE = 50 * 1024 * 1024  # 50 MB for video uploads
MAX_IMAGE_PIXELS = 20_000_000

HF_REPO_ID = "vinayk2005/FaceVision-AI"
HF_FILENAME = "facevision_v2_lite.tflite"
HF_TOKEN = os.getenv("HF_TOKEN", None)

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/avi", "video/quicktime", "video/webm", "video/x-matroska"}

IMAGE_REQUIREMENTS = (
    "Please upload a clear facial image with these requirements: "
    "JPEG, PNG or WEBP format; minimum resolution 32x32 pixels; "
    "maximum file size 10 MB; maximum resolution 20 megapixels. "
    "Use a front-facing face image with good lighting, "
    "a clearly visible face and minimal obstruction."
)

ETHNICITY_CLASSES = [
    "White",
    "Black",
    "Asian",
    "Indian",
    "Others"
]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FaceVisionAI")

# Load OpenCV Haar Cascade for fast face detection in Video & Live Webcam
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# --------------------------------------------------
# 2. GLOBAL MODEL
# --------------------------------------------------

interpreter: Optional[Interpreter] = None
interpreter_lock = Lock()
TFLITE_OUTPUT_ORDER = (1, 0, 2)


# --------------------------------------------------
# 3. RESPONSE SCHEMAS
# --------------------------------------------------

class HealthResponse(BaseModel):
    api_status: str
    model_status: str


class ModelInfoResponse(BaseModel):
    model_name: str
    architecture: str
    input_size: str
    outputs: list[str]
    model_loaded: bool


class PredictionResult(BaseModel):
    age: float = Field(ge=0, le=120)
    gender: str
    gender_confidence: float = Field(ge=0, le=1)
    ethnicity: str
    ethnicity_confidence: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    success: bool
    predictions: PredictionResult


class DetectedFacePrediction(BaseModel):
    bbox: list[int]  # [x, y, width, height]
    predictions: PredictionResult


class LivePredictionResponse(BaseModel):
    success: bool
    faces_detected: int
    results: list[DetectedFacePrediction]


class VideoFrameResult(BaseModel):
    frame_number: int
    timestamp_sec: float
    faces: list[DetectedFacePrediction]


class VideoPredictionResponse(BaseModel):
    success: bool
    total_frames_analyzed: int
    results: list[VideoFrameResult]


# --------------------------------------------------
# 4. LOAD MODEL ON STARTUP
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    global interpreter

    try:
        logger.info("Loading FaceVision AI LiteRT model.")
        from huggingface_hub import hf_hub_download

        local_model_path = Path(__file__).resolve().parent / "model" / HF_FILENAME
        if local_model_path.is_file():
            model_path = local_model_path
            logger.info("Using local LiteRT model at %s.", model_path)
        else:
            model_path = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=HF_FILENAME,
                token=HF_TOKEN,
            )

        loaded_interpreter = Interpreter(model_path=str(model_path), num_threads=1)
        loaded_interpreter.allocate_tensors()

        input_details = loaded_interpreter.get_input_details()
        output_details = loaded_interpreter.get_output_details()
        if len(input_details) != 1:
            raise RuntimeError("LiteRT model must have exactly one input.")
        input_detail = input_details[0]
        if tuple(input_detail["shape"][1:]) != (IMG_SIZE, IMG_SIZE, 3):
            raise RuntimeError(
                f"Unexpected LiteRT input shape: {tuple(input_detail['shape'])}"
            )
        if input_detail["dtype"] != np.float32:
            raise RuntimeError(
                f"Expected float32 LiteRT input, found {input_detail['dtype']}."
            )
        if len(output_details) != 3:
            raise RuntimeError("LiteRT model must have exactly three outputs.")
        if sorted(int(detail["shape"][-1]) for detail in output_details) != [1, 1, 5]:
            raise RuntimeError("LiteRT model output shapes do not match age, gender, ethnicity.")

        interpreter = loaded_interpreter
        logger.info("FaceVision AI LiteRT model loaded successfully.")
    except Exception:
        logger.exception("Failed to load LiteRT model.")
        raise

    try:
        yield
    finally:
        logger.info("FaceVision AI API shutting down.")


# --------------------------------------------------
# 5. INITIALIZE FASTAPI
# --------------------------------------------------

app = FastAPI(
    title="FaceVision AI API",
    description=(
        "Deep Learning API for estimating age, "
        "gender and ethnicity from facial images, videos, and live webcam."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# 6. MODEL VALIDATION
# --------------------------------------------------

def check_model():

    if interpreter is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model is currently unavailable."
        )


def run_inference(images: np.ndarray) -> list[np.ndarray]:
    current_interpreter = interpreter
    if current_interpreter is None:
        raise RuntimeError("Prediction interpreter is unavailable.")

    image_batch = np.asarray(images, dtype=np.float32)
    if image_batch.ndim != 4 or tuple(image_batch.shape[1:]) != (IMG_SIZE, IMG_SIZE, 3):
        raise ValueError(f"Unexpected inference input shape: {image_batch.shape}")

    with interpreter_lock:
        input_detail = current_interpreter.get_input_details()[0]
        if tuple(int(value) for value in input_detail["shape"]) != image_batch.shape:
            current_interpreter.resize_tensor_input(
                input_detail["index"],
                image_batch.shape,
                strict=True,
            )
            current_interpreter.allocate_tensors()
            input_detail = current_interpreter.get_input_details()[0]

        current_interpreter.set_tensor(
            input_detail["index"],
            image_batch.astype(input_detail["dtype"], copy=False),
        )
        current_interpreter.invoke()
        raw_outputs = [
            current_interpreter.get_tensor(detail["index"])
            for detail in current_interpreter.get_output_details()
        ]

    if len(raw_outputs) != len(TFLITE_OUTPUT_ORDER):
        raise ValueError("LiteRT model must return exactly three outputs.")

    # This exported model exposes gender, age, then ethnicity tensors.
    return [raw_outputs[index] for index in TFLITE_OUTPUT_ORDER]


# --------------------------------------------------
# 7. IMAGE VALIDATION AND PREPROCESSING
# --------------------------------------------------

def resnet50_preprocess_input(x: np.ndarray) -> np.ndarray:
    x = x[..., ::-1].copy().astype(np.float32)
    x[..., 0] -= 103.939
    x[..., 1] -= 116.779
    x[..., 2] -= 123.68
    return x


def preprocess_image(image_bytes: bytes):

    try:

        # Open uploaded image
        image = Image.open(io.BytesIO(image_bytes))

        # Validate image format
        if image.format not in ALLOWED_FORMATS:
            raise HTTPException(
                status_code=400,
                detail="Only JPEG, PNG and WEBP images are supported."
            )

        # Check image dimensions
        width, height = image.size

        if width < 32 or height < 32:
            raise HTTPException(
                status_code=400,
                detail="Image resolution is too small."
            )

        if width * height > MAX_IMAGE_PIXELS:
            raise HTTPException(
                status_code=400,
                detail="Image resolution is too large."
            )

        # Apply EXIF orientation
        image = ImageOps.exif_transpose(image)

        # Convert image into RGB
        image = image.convert("RGB")

        image_array = np.asarray(image, dtype=np.uint8)
        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        faces = FACE_CASCADE.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        if len(faces) > 0:
            x, y, face_width, face_height = max(
                faces,
                key=lambda face: face[2] * face[3]
            )
            padding = int(0.15 * face_width)
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.width, x + face_width + padding)
            y2 = min(image.height, y + face_height + padding)
            image = image.crop((x1, y1, x2, y2))

        # Resize image
        image = image.resize((IMG_SIZE, IMG_SIZE))

        # Convert image into NumPy array
        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        # ResNet50 preprocessing
        image_array = resnet50_preprocess_input(image_array)

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        return image_array

    except HTTPException:
        raise

    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=400,
            detail="Image file is too large to process."
        )

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file."
        )


# --------------------------------------------------
# 8. PREDICTION VALIDATION
# --------------------------------------------------

def validate_predictions(predictions):

    if not isinstance(predictions, (list, tuple)):
        raise ValueError("Unexpected model output format.")

    if len(predictions) != 3:
        raise ValueError("Model must return exactly three outputs.")

    age_pred, gender_pred, ethnicity_pred = predictions

    age_pred = np.asarray(age_pred)
    gender_pred = np.asarray(gender_pred)
    ethnicity_pred = np.asarray(ethnicity_pred)

    if age_pred.ndim != 2 or age_pred.shape[1] != 1 or age_pred.shape[0] == 0:
        raise ValueError("Invalid age prediction shape.")

    batch_size = age_pred.shape[0]
    if gender_pred.shape != (batch_size, 1):
        raise ValueError("Invalid gender prediction shape.")

    if ethnicity_pred.shape != (batch_size, 5):
        raise ValueError("Invalid ethnicity prediction shape.")

    # Validate numerical values
    for output in [age_pred, gender_pred, ethnicity_pred]:

        if not np.all(np.isfinite(output)):
            raise ValueError("Model returned invalid numerical values.")

    ages = age_pred[:, 0]
    gender_scores = gender_pred[:, 0]

    # Validate prediction ranges
    if np.any((ages < 0) | (ages > 120)):
        raise ValueError("Age prediction is outside the supported range.")

    if np.any((gender_scores < 0) | (gender_scores > 1)):
        raise ValueError("Invalid gender prediction probability.")

    if np.any((ethnicity_pred < 0) | (ethnicity_pred > 1)):
        raise ValueError("Invalid ethnicity prediction probabilities.")

    if not np.all(np.isclose(np.sum(ethnicity_pred, axis=1), 1.0, atol=0.01)):
        raise ValueError("Invalid ethnicity probability distribution.")

    return ages, gender_scores, ethnicity_pred


# --------------------------------------------------
# 8B. HELPER: DETECT & PREDICT FACES IN OPENCV FRAME
# --------------------------------------------------

def detect_and_predict_frame(bgr_frame: np.ndarray) -> list[dict]:
    """
    Detects faces in a BGR OpenCV frame, crops each face with slight padding,
    runs ResNet50 inference, and returns bounding boxes + formatted predictions.
    """
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    frame_h, frame_w = bgr_frame.shape[:2]
    boxes = []
    face_inputs = []

    for (x, y, w, h) in faces:
        # Add 15% padding around detected face for better context
        pad_w = int(w * 0.15)
        pad_h = int(h * 0.15)
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(frame_w, x + w + pad_w)
        y2 = min(frame_h, y + h + pad_h)

        face_crop = bgr_frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        # Convert BGR -> RGB and resize to 224x224
        face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        # Preprocess for ResNet50
        img_array = np.asarray(face_resized, dtype=np.float32)
        img_array = resnet50_preprocess_input(img_array)
        face_inputs.append(img_array)
        boxes.append([int(x), int(y), int(w), int(h)])

    if not face_inputs:
        return []

    predictions = run_inference(np.stack(face_inputs, axis=0))
    ages, gender_scores, ethnicity_predictions = validate_predictions(predictions)

    results = []
    for index, bbox in enumerate(boxes):
        age = float(ages[index])
        gender_score = float(gender_scores[index])
        ethnicity_scores = ethnicity_predictions[index]

        gender = "Female" if gender_score >= 0.5 else "Male"
        gender_confidence = gender_score if gender_score >= 0.5 else 1.0 - gender_score

        ethnicity_index = int(np.argmax(ethnicity_scores))
        ethnicity = ETHNICITY_CLASSES[ethnicity_index]
        ethnicity_confidence = float(ethnicity_scores[ethnicity_index])

        results.append({
            "bbox": bbox,
            "predictions": {
                "age": round(age, 1),
                "gender": gender,
                "gender_confidence": round(gender_confidence, 4),
                "ethnicity": ethnicity,
                "ethnicity_confidence": round(ethnicity_confidence, 4)
            }
        })

    return results


def decode_and_predict_frame(frame_bytes: bytes) -> Optional[list[dict]]:
    image_array = np.frombuffer(frame_bytes, np.uint8)
    bgr_frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if bgr_frame is None:
        return None
    return detect_and_predict_frame(bgr_frame)


def analyze_video(
    video_path: str,
    sample_rate_fps: int
) -> tuple[int, list[dict]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise HTTPException(status_code=400, detail="Unable to read video file.")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = max(1, int(round(fps / max(1, sample_rate_fps))))

        frame_idx = 0
        analyzed_count = 0
        video_results = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                detected_faces = detect_and_predict_frame(frame)
                analyzed_count += 1

                if detected_faces:
                    video_results.append({
                        "frame_number": frame_idx,
                        "timestamp_sec": round(frame_idx / fps, 2),
                        "faces": detected_faces
                    })

            frame_idx += 1

        return analyzed_count, video_results
    finally:
        cap.release()


# --------------------------------------------------
# 9. ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "success": True,
        "message": "Welcome to FaceVision AI API",
        "status": "Running",
        "documentation": "/docs"
    }


# --------------------------------------------------
# 10. HEALTH CHECK
# --------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse
)
def health():

    return {
        "api_status": "Running",
        "model_status": "Loaded" if interpreter is not None else "Not Loaded"
    }


# --------------------------------------------------
# 11. MODEL INFORMATION
# --------------------------------------------------

@app.get(
    "/model-info",
    response_model=ModelInfoResponse
)
def model_info():

    return {
        "model_name": "ResNet50",
        "architecture": "Multi-Task Learning",
        "input_size": "224x224x3",
        "outputs": [
            "Age",
            "Gender",
            "Ethnicity"
        ],
        "model_loaded": interpreter is not None
    }


# --------------------------------------------------
# 12. PREDICTION ENDPOINT (EXISTING IMAGE ENDPOINT)
# --------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictionResponse
)
async def predict(
    file: UploadFile = File(...)
):

    # Check whether model is loaded
    check_model()

    # Validate declared content type
    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp"
    }:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type."
        )

    try:

        # Read file with a size limit
        contents = await file.read(MAX_FILE_SIZE + 1)

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Maximum image size allowed is 10 MB."
            )

        # Validate and preprocess image
        image_array = await run_in_threadpool(preprocess_image, contents)

        # Generate predictions
        predictions = await run_in_threadpool(
            run_inference,
            image_array,
        )

        # Validate model outputs
        ages, gender_scores, ethnicity_predictions = validate_predictions(
            predictions
        )
        age = float(ages[0])
        gender_score = float(gender_scores[0])
        ethnicity_scores = ethnicity_predictions[0]

        # Decode gender
        gender = "Female" if gender_score > 0.5 else "Male"

        gender_confidence = (
            gender_score if gender_score > 0.5
            else 1.0 - gender_score
        )

        # Decode ethnicity
        ethnicity_index = int(
            np.argmax(ethnicity_scores)
        )

        ethnicity = ETHNICITY_CLASSES[ethnicity_index]

        ethnicity_confidence = float(
            ethnicity_scores[ethnicity_index]
        )

        # Return prediction response
        return {
            "success": True,
            "predictions": {
                "age": max(1, int(round(age))),
                "gender": gender,
                "gender_confidence": round(gender_confidence, 4),
                "ethnicity": ethnicity,
                "ethnicity_confidence": round(
                    ethnicity_confidence, 4
                )
            }
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="An internal prediction error occurred."
        )

    finally:
        await file.close()


# --------------------------------------------------
# 13. VIDEO FACE DETECTION & PREDICTION ENDPOINT
# --------------------------------------------------

@app.post(
    "/predict-video",
    response_model=VideoPredictionResponse
)
async def predict_video(
    file: UploadFile = File(...),
    sample_rate_fps: int = 1
):
    """
    Upload a video file (MP4, AVI, MOV, WEBM, MKV).
    Detects faces across sampled frames (default: 1 frame per second)
    and predicts age, gender, and ethnicity for each detected face.
    """
    check_model()

    if file.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Allowed: MP4, AVI, MOV, WEBM, MKV."
        )

    temp_video_path = None
    try:
        contents = await file.read(MAX_VIDEO_SIZE + 1)
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded video is empty.")
        if len(contents) > MAX_VIDEO_SIZE:
            raise HTTPException(status_code=413, detail="Maximum video size allowed is 50 MB.")

        # Save to temporary file for OpenCV VideoCapture
        suffix = Path(file.filename).suffix if file.filename else ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(contents)
            video_path = tmp.name
            temp_video_path = video_path

        analyzed_count, video_results = await run_in_threadpool(
            analyze_video,
            video_path,
            sample_rate_fps
        )

        return {
            "success": True,
            "total_frames_analyzed": analyzed_count,
            "results": video_results
        }

    except HTTPException:
        raise
    except Exception:
        logger.exception("Video prediction failed.")
        raise HTTPException(status_code=500, detail="An internal video prediction error occurred.")
    finally:
        await file.close()
        if temp_video_path and os.path.exists(temp_video_path):
            os.remove(temp_video_path)


# --------------------------------------------------
# 14. LIVE WEBCAM FRAME PREDICTION (HTTP POST)
# --------------------------------------------------

@app.post(
    "/predict-live",
    response_model=LivePredictionResponse
)
async def predict_live_frame(
    file: UploadFile = File(...)
):
    """
    Accepts a single webcam snapshot/frame (JPEG/PNG/WEBP),
    automatically detects all faces in the frame, and returns
    bounding boxes + age/gender/ethnicity predictions.
    """
    check_model()

    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=400, detail="Unsupported frame image type.")

    try:
        contents = await file.read(MAX_FILE_SIZE + 1)
        if not contents:
            raise HTTPException(status_code=400, detail="Empty frame received.")

        results = await run_in_threadpool(decode_and_predict_frame, contents)
        if results is None:
            raise HTTPException(status_code=400, detail="Corrupted frame data.")

        return {
            "success": True,
            "faces_detected": len(results),
            "results": results
        }

    except HTTPException:
        raise
    except Exception:
        logger.exception("Live frame prediction failed.")
        raise HTTPException(status_code=500, detail="An internal live prediction error occurred.")
    finally:
        await file.close()


# --------------------------------------------------
# 15. REAL-TIME WEBCAM STREAMING (WEBSOCKET)
# --------------------------------------------------

@app.websocket("/ws/live")
async def websocket_live_stream(websocket: WebSocket):
    """
    Real-time WebSocket endpoint for continuous live webcam feeds.
    Frontend sends raw JPEG/PNG frame bytes; backend replies with JSON
    containing bounding boxes and predictions for every detected face.
    """
    await websocket.accept()

    if interpreter is None:
        await websocket.send_json({"success": False, "error": "Model not loaded."})
        await websocket.close()
        return

    try:
        while True:
            frame_bytes = await websocket.receive_bytes()
            results = await run_in_threadpool(
                decode_and_predict_frame,
                frame_bytes
            )
            if results is None:
                await websocket.send_json({"success": False, "error": "Invalid frame bytes."})
                continue

            await websocket.send_json({
                "success": True,
                "faces_detected": len(results),
                "results": results
            })

    except WebSocketDisconnect:
        logger.info("Live webcam WebSocket client disconnected.")
    except Exception:
        logger.exception("WebSocket live stream error.")
        await websocket.close()