# IMDB Sentiment Analysis

A neural network project for binary sentiment classification on movie reviews.

## Problem Statement

Predict whether a movie review expresses **positive** or **negative** sentiment using a simple feedforward neural network.

## Dataset

- **IMDB Movie Reviews Dataset** (50K reviews)
- 25,000 positive reviews + 25,000 negative reviews
- Binary classification: 0 = Negative, 1 = Positive
- Source: Keras built-in dataset (`tensorflow.keras.datasets.imdb`)

## Model Architecture

A simple feedforward neural network:

```
Input (word indices)
        ↓
Embedding(10000, 16)      # Word embeddings
        ↓
GlobalAveragePooling1D()  # Sequence aggregation
        ↓
Dense(16, ReLU)           # Hidden layer
        ↓
Dense(1, Sigmoid)         # Binary output
```

**Why this architecture?**
- No complexity (easy to explain in interviews)
- Fast to train
- Achieves ~85% accuracy
