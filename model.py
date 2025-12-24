"""
Neural Network Model for Sentiment Analysis

A simple feedforward neural network for binary classification:
- Embedding layer for word representations
- GlobalAveragePooling for sequence aggregation
- Dense layers with ReLU and Sigmoid activation
"""

from tensorflow import keras
from tensorflow.keras import layers


def create_model(vocab_size=10000, embedding_dim=16, max_length=256):
    """
    Create a simple neural network for sentiment classification.
    
    Args:
        vocab_size: Size of vocabulary (default: 10000)
        embedding_dim: Dimension of word embeddings (default: 16)
        max_length: Maximum sequence length (default: 256)
    
    Returns:
        Compiled Keras model
    """
    model = keras.Sequential([
        # Embedding layer: converts word indices to dense vectors
        layers.Embedding(vocab_size, embedding_dim, input_length=max_length),
        
        # GlobalAveragePooling: averages across sequence dimension
        layers.GlobalAveragePooling1D(),
        
        # Hidden layer with ReLU activation
        layers.Dense(16, activation='relu'),
        
        # Output layer with sigmoid for binary classification
        layers.Dense(1, activation='sigmoid')
    ])
    
    return model


if __name__ == "__main__":
    # Quick test of model creation
    model = create_model()
    model.summary()
