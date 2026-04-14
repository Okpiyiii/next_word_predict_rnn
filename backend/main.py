from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import numpy as np

# Set up logging for more descriptive feedback
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# To defer tensorflow import slightly in case it's slow
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

app = FastAPI(title="Next Word Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global models
max_len = 0
tokenizer = None
model = None
input_len = 0

@app.on_event("startup")
async def load_resources():
    global max_len, tokenizer, model, input_len
    
    logger.info("Loading max_len.pkl...")
    try:
        with open("max_len.pkl", "rb") as f:
            max_len = pickle.load(f)
        logger.info(f"Loaded max_len: {max_len}")
    except Exception as e:
        logger.error(f"Error loading max_len.pkl: {e}")

    logger.info("Loading tokenizer.pkl...")
    try:
        with open("tokenizer.pkl", "rb") as f:
            tokenizer = pickle.load(f)
        logger.info("Tokenizer loaded successfully.")
    except Exception as e:
        logger.error(f"Error loading tokenizer.pkl: {e}")

    logger.info("Loading lstm_model.h5...")
    try:
        model = load_model("lstm_model.h5")
        logger.info("Model loaded successfully.")
        
        if model.input_shape:
            # model.input_shape is usually (None, sequence_length)
            input_len = model.input_shape[1]
        else:
            input_len = max_len - 1
            
        logger.info(f"Target sequence input length determined as: {input_len}")
    except Exception as e:
        logger.error(f"Error loading lstm_model.h5: {e}")

class PredictRequest(BaseModel):
    text: str

@app.post("/predict")
async def predict_word(req: PredictRequest):
    if not req.text or not req.text.strip():
        return {"predicted_word": ""}

    if tokenizer is None or model is None:
        return {"predicted_word": "", "error": "Model not loaded properly"}

    try:
        # Tokenize
        sequence = tokenizer.texts_to_sequences([req.text])[0]
        
        # If no recognizable words, return empty
        if not sequence:
            return {"predicted_word": ""}

        # Pad sequence
        pad_len = input_len if input_len > 0 else (max_len - 1)
        padded = pad_sequences([sequence], maxlen=pad_len, padding='pre')

        # Predict
        pred = model.predict(padded, verbose=0)
        pred_idx = np.argmax(pred, axis=-1)[0]

        # Map index to word
        # In keras Tokenizer, word_index gets created; iterating it is typical
        predicted_word = ""
        for word, index in tokenizer.word_index.items():
            if index == pred_idx:
                predicted_word = word
                break

        # Append space for formatting on frontend
        if predicted_word:
            predicted_word = " " + predicted_word

        return {"predicted_word": predicted_word}
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {"predicted_word": "", "error": str(e)}

from fastapi.responses import FileResponse
import os

@app.get("/")
async def root():
    # Adjusted path because main.py will run from inside the backend/ folder
    html_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "app.html")
    return FileResponse(html_path)
