import numpy as np

# 1. Create the embedding table (weights)

# PyTorch initializes this from a standard normal distribution N(0, 1)

embedding_weights = np.random.randn(vocab_size, d_model).astype(np.float32)

# 2. Forward pass: look up token IDs by row indexing

tokens = np.array([1, 2, 3])

embedded = embedding_weights[tokens]  # shape: (3, d_model)

# 3. For the Transformer step, scale by sqrt(d_model)

scaled = embedded * np.sqrt(d_model)