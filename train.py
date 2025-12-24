"""
Training Script for IMDB Sentiment Analysis

Loads the IMDB dataset and trains the sentiment classifier.
"""

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

from model import create_model


# Hyperparameters
VOCAB_SIZE = 10000
MAX_LENGTH = 256
EMBEDDING_DIM = 16
EPOCHS = 5
BATCH_SIZE = 32


def load_data():
    """
    Load and preprocess the IMDB dataset.
    
    Returns:
        Tuple of (x_train, y_train), (x_test, y_test)
    """
    print("Loading IMDB dataset...")
    
    # Load dataset with vocabulary limited to top 10,000 words
    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
    
    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")
    
    # Pad sequences to fixed length
    print(f"Padding sequences to length {MAX_LENGTH}...")
    x_train = pad_sequences(x_train, maxlen=MAX_LENGTH, padding='post', truncating='post')
    x_test = pad_sequences(x_test, maxlen=MAX_LENGTH, padding='post', truncating='post')
    
    print("Data preprocessing complete!")
    
    return (x_train, y_train), (x_test, y_test)


def train_model(x_train, y_train, x_test, y_test):
    """
    Create, compile, and train the sentiment model.
    
    Args:
        x_train: Training features
        y_train: Training labels
        x_test: Test features (for validation)
        y_test: Test labels (for validation)
    
    Returns:
        Trained model and training history
    """
    print("\n" + "="*50)
    print("Creating model...")
    print("="*50)
    
    # Create model
    model = create_model(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        max_length=MAX_LENGTH
    )
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Train model
    print("\n" + "="*50)
    print("Training model...")
    print("="*50)
    
    history = model.fit(
        x_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(x_test, y_test),
        verbose=1
    )
    
    return model, history


if __name__ == "__main__":
    # Load data
    (x_train, y_train), (x_test, y_test) = load_data()
    
    # Train model
    model, history = train_model(x_train, y_train, x_test, y_test)
    
    # Save model
    MODEL_PATH = "sentiment_model.keras"
    print(f"\nSaving model to {MODEL_PATH}...")
    model.save(MODEL_PATH)
    print("Model saved successfully!")
    
    # Print final results
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)
    print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")


