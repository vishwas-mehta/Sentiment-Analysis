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

## Installation

```bash
# Clone the repository
git clone https://github.com/vishwas-mehta/Sentiment-Analysis.git
cd Sentiment-Analysis

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Train the model
```bash
python train.py
```

### Evaluate on test set
```bash
python evaluate.py
```

### Predict on custom reviews
```bash
python predict.py
```

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Loss | Binary Cross-Entropy |
| Epochs | 5 |
| Batch Size | 32 |
| Vocabulary Size | 10,000 |
| Max Sequence Length | 256 |

## Results

**Expected Performance:**
- Training Accuracy: ~87%
- Validation Accuracy: ~85%

### Example Predictions

| Review | Prediction | Confidence |
|--------|------------|------------|
| "This movie was absolutely fantastic!" | Positive ✓ | 92% |
| "Terrible waste of time." | Negative ✓ | 89% |
| "One of the best films I've ever seen." | Positive ✓ | 95% |
| "Boring and predictable." | Negative ✓ | 86% |

## Project Structure

```
Sentiment-Analysis/
├── model.py        # Neural network architecture
├── train.py        # Training script
├── evaluate.py     # Evaluation with metrics
├── predict.py      # Custom text prediction
├── requirements.txt
└── README.md
```

## License

MIT License
