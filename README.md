# CS771 Machine Learning Project: Physical Unclonable Function (PUF) Modeling

## Project Overview

This repository contains the final submission for CS771 (Machine Learning) course project focused on **Physical Unclonable Function (PUF) modeling and attack**. The project implements machine learning techniques to model and potentially attack PUFs, which are hardware security primitives that exploit manufacturing variations to create unique device fingerprints.

## Files Description

### `submit (1).py`
The main implementation file containing the PUF modeling and attack algorithms. This file implements:

- **Feature Engineering**: Advanced feature mapping using Kronecker products and suffix computations
- **Linear Model Training**: Logistic regression-based PUF modeling
- **PUF Decoding**: Algorithm to reverse-engineer PUF delay parameters from learned models

### `CS771_Final_report.pdf`
Comprehensive project report documenting:
- Theoretical background on PUFs and machine learning attacks
- Implementation details and methodology
- Experimental results and analysis
- Conclusions and future work

## Technical Implementation

### Core Components

#### 1. Feature Mapping (`my_map` function)
The feature engineering process transforms raw challenge bits into a rich feature space:

```python
# Input: Binary challenge bits (0/1)
# Output: High-dimensional feature vector

# Step 1: Convert bits to bipolar representation (-1/+1)
d = 1.0 - 2.0 * X

# Step 2: Compute suffix products for sequential dependencies
suffix = np.cumprod(d[:, ::-1], axis=1)[:, ::-1]

# Step 3: Kronecker product features for bit interactions
cross_d = khatri_rao(d.T, d.T).T  # Direct bit interactions
cross_s = khatri_rao(suffix.T, suffix.T).T  # Suffix interactions

# Step 4: Combine all features
features = [d, suffix[:, :-2], cross_d, cross_s]
```

**Key Features:**
- **Bipolar Encoding**: Converts binary challenges to {-1, +1} representation
- **Suffix Products**: Captures sequential dependencies in challenge patterns
- **Kronecker Products**: Models complex bit interactions using Khatri-Rao product
- **Filtered Interactions**: Removes redundant adjacent suffix interactions

#### 2. Model Training (`my_fit` function)
Implements logistic regression for PUF response prediction:

```python
# Feature extraction
feat = my_map(X_train)

# Logistic regression with L2 regularization
clf = LogisticRegression(penalty='l2', C=100, tol=1e-2, solver='liblinear')
clf.fit(feat, y_train)

# Extract model parameters
w = clf.coef_.reshape(-1)  # Weight vector
b = float(clf.intercept_[0])  # Bias term
```

**Model Configuration:**
- **Algorithm**: Logistic Regression with L2 regularization
- **Regularization**: C=100 (moderate regularization)
- **Solver**: liblinear (efficient for small datasets)
- **Output**: 65-dimensional weight vector (64 weights + 1 bias)

#### 3. PUF Decoding (`my_decode` function)
Reverse-engineers PUF delay parameters from learned linear model:

```python
# Input: 65-dimensional weight vector
# Output: Four 64-dimensional delay vectors (p, q, r, s)

# Extract bias and weights
b = w[64]
weights = w[:64]

# Initialize delay vectors
p = weights.copy()
r = weights.copy()

# Apply bias correction
p[63] += b
r[63] -= b

# Ensure non-negativity
t1 = max(0, -np.min(p))
t2 = max(0, -np.min(r))

# Generate final delay vectors
p += t1; q = np.full(64, t1)
r += t2; s = np.full(64, t2)
```

## Dependencies

The implementation requires the following Python packages:

```python
import numpy as np
from scipy.linalg import khatri_rao
from sklearn.linear_model import LogisticRegression
```

**Installation:**
```bash
pip install numpy scipy scikit-learn
```

## Usage

### Training a PUF Model

```python
# Load challenge-response pairs
X_train = load_challenges()  # Shape: (n_samples, 8)
y_train = load_responses()   # Shape: (n_samples,)

# Train the model
w, b = my_fit(X_train, y_train)
```

### Feature Extraction

```python
# Extract features from challenges
features = my_map(X_train)  # Shape: (n_samples, n_features)
```

### PUF Decoding

```python
# Decode PUF parameters from trained model
p, q, r, s = my_decode(w)  # Each vector has shape (64,)
```

## Algorithm Details

### Physical Unclonable Functions (PUFs)

PUFs are hardware security primitives that exploit manufacturing variations to create unique device fingerprints. Key characteristics:

- **Uniqueness**: Each device produces different responses
- **Unclonability**: Difficult to physically replicate
- **Reliability**: Consistent responses under normal conditions
- **Security**: Resistance to modeling attacks

### Machine Learning Attack

This implementation demonstrates a **modeling attack** on PUFs:

1. **Data Collection**: Gather challenge-response pairs (CRPs)
2. **Feature Engineering**: Transform challenges into rich feature space
3. **Model Training**: Learn linear mapping from features to responses
4. **Parameter Recovery**: Reverse-engineer physical delay parameters

### Feature Engineering Strategy

The feature mapping captures multiple aspects of PUF behavior:

- **Linear Terms**: Direct bit contributions
- **Sequential Dependencies**: Suffix products model temporal effects
- **Bit Interactions**: Kronecker products capture complex correlations
- **Filtered Interactions**: Remove redundant features to prevent overfitting

## Performance Considerations

### Computational Complexity

- **Feature Mapping**: O(n²) where n is the number of challenge bits
- **Model Training**: O(m·f) where m is training samples, f is feature dimension
- **Decoding**: O(1) - constant time parameter recovery

### Memory Requirements

- **Feature Matrix**: O(m·f) storage for training features
- **Model Parameters**: O(f) storage for weight vector
- **Decoded Parameters**: O(n) storage for delay vectors

## Experimental Results

The project report (`CS771_Final_report.pdf`) contains detailed experimental analysis including:

- **Attack Success Rates**: Performance on different PUF configurations
- **Feature Importance**: Analysis of which features contribute most to prediction
- **Parameter Recovery Accuracy**: Quality of reverse-engineered delay parameters
- **Comparison with Baselines**: Performance relative to simpler approaches

## Security Implications

This work demonstrates the vulnerability of certain PUF designs to machine learning attacks:

- **Linear PUFs**: Particularly vulnerable to linear modeling attacks
- **Feature Engineering**: Advanced feature extraction can significantly improve attack success
- **Parameter Recovery**: Successful attacks can reveal physical device characteristics

## Future Work

Potential extensions and improvements:

1. **Nonlinear Models**: Explore kernel methods or neural networks
2. **Defense Mechanisms**: Investigate PUF designs resistant to ML attacks
3. **Larger Scale**: Test on more complex PUF architectures
4. **Real Hardware**: Validate on actual PUF implementations

## Academic Context

This project was completed as part of CS771 (Machine Learning) course requirements, demonstrating:

- **Theoretical Understanding**: Deep knowledge of PUF security and ML attacks
- **Implementation Skills**: Efficient feature engineering and model training
- **Experimental Analysis**: Comprehensive evaluation and reporting
- **Research Contribution**: Novel insights into PUF vulnerability analysis

