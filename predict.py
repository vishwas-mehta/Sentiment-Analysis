"""
Custom Text Prediction for IMDB Sentiment Analysis

Predict sentiment on user-provided movie reviews.
"""

import numpy as np
from tensorflow import keras
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Hyperparameters (must match training)
VOCAB_SIZE = 10000
MAX_LENGTH = 256
MODEL_PATH = "sentiment_model.keras"


def get_word_index():
    """Get word-to-index mapping from IMDB dataset."""
    word_index = imdb.get_word_index()
    # Add special tokens
    word_index = {k: (v + 3) for k, v in word_index.items()}
    word_index["<PAD>"] = 0
    word_index["<START>"] = 1
    word_index["<UNK>"] = 2
    word_index["<UNUSED>"] = 3
    return word_index


def encode_text(text, word_index):
    """
    Convert text to sequence of integers.
    
    Args:
        text: Input text string
        word_index: Word-to-index mapping
    
    Returns:
        Padded sequence of integers
    """
    # Tokenize and encode
    words = text.lower().replace(',', '').replace('.', '').replace('!', '').split()
    encoded = [word_index.get(word, 2) for word in words]  # 2 is <UNK>
    
    # Filter out words beyond vocabulary
    encoded = [idx if idx < VOCAB_SIZE else 2 for idx in encoded]
    
    # Pad sequence
    padded = pad_sequences([encoded], maxlen=MAX_LENGTH, padding='post', truncating='post')
    
    return padded


def predict_sentiment(model, text, word_index):
    """
    Predict sentiment for a given text.
    
    Args:
        model: Trained Keras model
        text: Input text string
        word_index: Word-to-index mapping
    
    Returns:
        Tuple of (sentiment, confidence)
    """
    encoded = encode_text(text, word_index)
    prediction = model.predict(encoded, verbose=0)[0][0]
    
    sentiment = "Positive" if prediction > 0.5 else "Negative"
    confidence = prediction if prediction > 0.5 else 1 - prediction
    
    return sentiment, confidence, prediction


# Sample reviews to test
SAMPLE_REVIEWS = [
    "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged throughout.",
    "Terrible waste of time. The story made no sense and the acting was wooden.",
    "A masterpiece of cinema. Beautiful cinematography and a touching story.",
    "I fell asleep halfway through. Boring and predictable.",
    "One of the best films I've ever seen. Highly recommend!",
    "The movie was okay, nothing special but not terrible either.",
    "Worst movie of the year. Don't waste your money.",
    "An incredible journey with memorable characters and stunning visuals.",
    "I expected more from this director. Very disappointing.",
    "A fun and entertaining movie for the whole family!"
]


if __name__ == "__main__":
    # Load model
    print(f"Loading model from {MODEL_PATH}...")
    model = keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!\n")
    
    # Get word index
    word_index = get_word_index()
    
    # Predict on sample reviews
    print("="*60)
    print("Custom Review Predictions")
    print("="*60)
    
    for i, review in enumerate(SAMPLE_REVIEWS, 1):
        sentiment, confidence, raw_score = predict_sentiment(model, review, word_index)
        
        print(f"\n[{i}] \"{review[:60]}...\"" if len(review) > 60 else f"\n[{i}] \"{review}\"")
        print(f"    → {sentiment} ({confidence:.1%} confidence) [raw: {raw_score:.4f}]")
