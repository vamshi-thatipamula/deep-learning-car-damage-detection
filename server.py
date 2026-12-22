import io
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import UnidentifiedImageError
from model_helper import predict, load_model

CONFIDENCE_THRESHOLD = 70   # below this, ask for a human check
ALLOWED_TYPES = {"image/jpeg", "image/png"}

app = FastAPI(
    title="Car Damage Detection API",
    description="Upload a front or rear car photo to get the predicted damage class.",
)


@app.on_event("startup")
def startup():
    load_model()   # load the model once when the server starts


@app.get("/")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
async def get_prediction(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Please upload a JPG or PNG image.")

    try:
        image_bytes = await file.read()
        label, confidence = predict(io.BytesIO(image_bytes))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="The file could not be read as an image.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    return {
        "prediction": label,
        "confidence": confidence,
        "needs_human_review": confidence < CONFIDENCE_THRESHOLD,
    }