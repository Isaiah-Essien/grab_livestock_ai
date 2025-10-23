from fastapi import FastAPI, File, UploadFile, HTTPException
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import io
import os

# Initialize FastAPI
app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the pre-trained model (following your exact pattern)
model = load_model("./goat_orf_mobilenet.h5")


def preprocess_goat_image(image_bytes, target_size=(224, 224)):
    """
    Preprocess the uploaded goat image for prediction.
    Args:
        image_bytes: Bytes of the uploaded image.
        target_size: Desired size for the image (height, width).

    Returns:
        numpy array: Preprocessed image ready for the model.
    """
    # Convert bytes to PIL Image
    image = Image.open(io.BytesIO(image_bytes))

    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Resize image
    image = image.resize(target_size)

    # Convert to array and apply MobileNetV2 preprocessing (exact same as your notebook)
    image_array = np.array(image)
    image_array = preprocess_input(image_array)

    return np.expand_dims(image_array, axis=0)


def predict_goat_health(image_bytes, model, target_size=(224, 224)):
    """
    Predict whether a goat has ORF or is healthy.
    Args:
        image_bytes: Bytes of the input image.
        model: Trained goat classification model.
        target_size (tuple): Size to resize the input image.

    Returns:
        tuple: Prediction class and confidence score.
    """
    preprocessed_image = preprocess_goat_image(image_bytes, target_size)
    prediction = model.predict(preprocessed_image)[0]  # Remove batch dimension

    # Get the predicted class and confidence
    class_idx = np.argmax(prediction)
    confidence = float(prediction[class_idx])

    # Your classes from notebook
    classes = ['orf', 'goat_healthy']
    class_names = ['ORF Goat (Sick)', 'Healthy Goat']

    return class_names[class_idx], classes[class_idx], confidence


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Endpoint to predict goat health status (ORF vs Healthy).
    Args:
        file: Uploaded goat image file.

    Returns:
        JSON: Prediction results with confidence.
    """
    try:
        # Validate file type
        allowed_extensions = {'.png', '.jpg', '.jpeg', '.gif', '.bmp'}
        file_extension = os.path.splitext(file.filename.lower())[1]
        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type. Allowed: {', '.join(allowed_extensions)}"
            )

        contents = await file.read()

        # Validate file size (max 10MB)
        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=400, detail="File too large (max 10MB)")

        # Make prediction
        prediction, class_name, confidence = predict_goat_health(
            contents, model)

        # Clear prediction message based on 50% threshold
        if class_name == 'orf' and confidence >= 0.5:
            clear_prediction = f"SICK - {prediction}"
            health_status = "sick"
        elif class_name == 'orf' and confidence < 0.5:
            clear_prediction = "NOT SICK - Low confidence for ORF detection"
            health_status = "healthy"
        elif class_name == 'goat_healthy':
            clear_prediction = "NOT SICK - Healthy Goat"
            health_status = "healthy"
        else:
            clear_prediction = prediction
            health_status = "unknown"

        # Format the response with clear messages
        return {
            "prediction": prediction,
            "clear_prediction": clear_prediction,
            "health_status": health_status,
            "class": class_name,
            "confidence": f"{confidence:.2%}",  # 2 decimal places
            "raw_confidence": round(confidence, 4),  # 4 decimal places for raw
            "is_sick": health_status == "sick",
            "status": "success"
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health/")
async def health_check():
    """
    Health check endpoint to verify API and model are working.
    """
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_type": "Goat ORF Classification",
        "endpoints": {
            "predict": "POST /predict/",
            "health": "GET /health/"
        }
    }


@app.get("/")
async def root():
    """
    Root endpoint with API information.
    """
    return {
        "message": "Goat ORF Detection API",
        "status": "running",
        "description": "Classify goats as ORF (sick) or Healthy using AI",
        "endpoints": {
            "predict": "POST /predict/ - Upload goat image for analysis",
            "health": "GET /health/ - API health check"
        }
    }

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
