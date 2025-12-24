"""
Training Script for IMDB Sentiment Analysis

Loads the IMDB dataset and prepares it for training.
"""

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Hyperparameters
VOCAB_SIZE = 10000
MAX_LENGTH = 256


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


if __name__ == "__main__":
    # Test data loading
    (x_train, y_train), (x_test, y_test) = load_data()
    print(f"\nTraining data shape: {x_train.shape}")
    print(f"Test data shape: {x_test.shape}")
