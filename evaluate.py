"""
Evaluation Script for IMDB Sentiment Analysis

Load trained model and evaluate on test set.
"""

import numpy as np
from tensorflow import keras
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import confusion_matrix


# Hyperparameters (must match training)
VOCAB_SIZE = 10000
MAX_LENGTH = 256
MODEL_PATH = "sentiment_model.keras"


def load_test_data():
    """Load and preprocess test data."""
    print("Loading test data...")
    
    (_, _), (x_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
    x_test = pad_sequences(x_test, maxlen=MAX_LENGTH, padding='post', truncating='post')
    
    print(f"Test samples: {len(x_test)}")
    return x_test, y_test


def evaluate_model(model, x_test, y_test):
    """
    Evaluate model on test set.
    
    Args:
        model: Trained Keras model
        x_test: Test features
        y_test: Test labels
    
    Returns:
        Test loss and accuracy
    """
    print("\n" + "="*50)
    print("Evaluating model on test set...")
    print("="*50)
    
    loss, accuracy = model.evaluate(x_test, y_test, verbose=1)
    
    print(f"\nTest Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    
    return loss, accuracy


def show_confusion_matrix(model, x_test, y_test):
    """
    Generate and display confusion matrix.
    
    Args:
        model: Trained Keras model
        x_test: Test features
        y_test: Test labels
    """
    print("\n" + "="*50)
    print("Confusion Matrix")
    print("="*50)
    
    # Get predictions
    y_pred_prob = model.predict(x_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Display
    print(f"\n              Predicted")
    print(f"              Neg    Pos")
    print(f"Actual Neg   {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"Actual Pos   {cm[1][0]:5d}  {cm[1][1]:5d}")
    
    # Calculate metrics
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    print(f"\nPrecision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")


def show_example_predictions(model, x_test, y_test, num_examples=10):
    """
    Display sample predictions with confidence scores.
    
    Args:
        model: Trained Keras model
        x_test: Test features
        y_test: Test labels
        num_examples: Number of examples to show
    """
    print("\n" + "="*50)
    print(f"Sample Predictions ({num_examples} examples)")
    print("="*50)
    
    # Get predictions for first N samples
    samples = x_test[:num_examples]
    y_pred_prob = model.predict(samples, verbose=0).flatten()
    
    # Get word index for decoding
    word_index = imdb.get_word_index()
    reverse_word_index = {v: k for k, v in word_index.items()}
    
    for i in range(num_examples):
        # Decode review (first 50 words)
        decoded_words = []
        for idx in x_test[i][:50]:
            if idx >= 3:
                word = reverse_word_index.get(idx - 3, '?')
                decoded_words.append(word)
        review_snippet = ' '.join(decoded_words)[:80] + "..."
        
        # Get prediction details
        confidence = y_pred_prob[i]
        predicted = "Positive" if confidence > 0.5 else "Negative"
        actual = "Positive" if y_test[i] == 1 else "Negative"
        correct = "✓" if (confidence > 0.5) == y_test[i] else "✗"
        
        print(f"\n[{i+1}] {correct}")
        print(f"    Review: \"{review_snippet}\"")
        print(f"    Actual: {actual} | Predicted: {predicted} ({confidence:.2%})")


if __name__ == "__main__":
    # Load test data
    x_test, y_test = load_test_data()
    
    # Load trained model
    print(f"\nLoading model from {MODEL_PATH}...")
    model = keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
    
    # Evaluate
    loss, accuracy = evaluate_model(model, x_test, y_test)
    
    # Show confusion matrix
    show_confusion_matrix(model, x_test, y_test)
    
    # Show example predictions
    show_example_predictions(model, x_test, y_test)
