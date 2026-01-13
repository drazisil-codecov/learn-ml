"""
================================================================================
01_numpy_from_scratch.py - Build a Neural Network with Just NumPy
================================================================================

This file builds a neural network from scratch using only NumPy.
No PyTorch, no TensorFlow - just raw matrix math.

GOAL: Understand what's ACTUALLY happening inside a neural network.

KEY CONCEPTS COVERED:
1. What parameters/weights are (just matrices of numbers)
2. Forward pass (data flows through, gets transformed)
3. Loss function (measures how wrong we are)
4. Backward pass (calculates how to adjust weights)
5. Gradient descent (actually adjusting the weights)

================================================================================
"""

import numpy as np

# Set random seed for reproducibility
# (so you get the same results each time you run)
np.random.seed(42)


# ==============================================================================
# PART 1: Understanding Matrices and Vectors
# ==============================================================================

print("=" * 70)
print("PART 1: Understanding Matrices and Vectors")
print("=" * 70)

# A VECTOR is a 1D array of numbers
# Think of it as a list of features describing something
vector = np.array([1.0, 2.0, 3.0, 4.0])
print(f"\nA vector (shape {vector.shape}):")
print(f"  {vector}")
print(f"  This could represent: 4 features of an input")

# A MATRIX is a 2D array of numbers
# In neural networks, weight matrices transform vectors
matrix = np.array([
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6],
    [0.7, 0.8, 0.9],
    [1.0, 1.1, 1.2]
])
print(f"\nA matrix (shape {matrix.shape}):")
print(matrix)
print(f"  4 rows, 3 columns")
print(f"  In neural networks: transforms 4-dim vectors into 3-dim vectors")

# MATRIX MULTIPLICATION: The core operation of neural networks
# vector @ matrix = new vector
# [1, 4] @ [4, 3] = [1, 3]
result = vector @ matrix
print(f"\nMatrix multiplication: vector @ matrix")
print(f"  {vector.shape} @ {matrix.shape} = {result.shape}")
print(f"  Result: {result}")

# What just happened? Each output is a weighted sum:
# result[0] = 1.0*0.1 + 2.0*0.4 + 3.0*0.7 + 4.0*1.0 = 7.0
print(f"\n  Manual calculation of result[0]:")
print(f"  1.0*0.1 + 2.0*0.4 + 3.0*0.7 + 4.0*1.0 = {1.0*0.1 + 2.0*0.4 + 3.0*0.7 + 4.0*1.0}")


# ==============================================================================
# PART 2: The Neural Network Class
# ==============================================================================

print("\n" + "=" * 70)
print("PART 2: Building a Neural Network Class")
print("=" * 70)


class NeuralNetwork:
    """
    A simple 2-layer neural network built from scratch.
    
    Architecture:
        Input (2 features) 
            → Hidden Layer (16 neurons) 
            → Output (1 value)
    
    The PARAMETERS (what the network learns) are:
        - W1: weights from input to hidden (shape: 2 x 16)
        - b1: biases for hidden layer (shape: 16)
        - W2: weights from hidden to output (shape: 16 x 1)
        - b2: bias for output (shape: 1)
    
    Total parameters: 2*16 + 16 + 16*1 + 1 = 65 parameters
    """
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initialize the network with random weights.
        
        We multiply by 0.01 to start with small weights.
        This helps training stability.
        """
        print(f"\n  Creating network: {input_size} → {hidden_size} → {output_size}")
        
        # ----- THESE ARE THE PARAMETERS (the learned weights) -----
        
        # Layer 1: input → hidden
        # W1 shape: [input_size, hidden_size] = [2, 16]
        # Each row corresponds to one input feature
        # Each column corresponds to one hidden neuron
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        
        # Bias for layer 1: one bias per hidden neuron
        self.b1 = np.zeros(hidden_size)
        
        # Layer 2: hidden → output
        # W2 shape: [hidden_size, output_size] = [16, 1]
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        
        # Bias for layer 2: one bias per output
        self.b2 = np.zeros(output_size)
        
        # Count total parameters
        total_params = (
            self.W1.size +  # 2 * 16 = 32
            self.b1.size +  # 16
            self.W2.size +  # 16 * 1 = 16
            self.b2.size    # 1
        )
        print(f"  Total parameters: {total_params}")
        print(f"    W1: {self.W1.shape} = {self.W1.size} parameters")
        print(f"    b1: {self.b1.shape} = {self.b1.size} parameters")
        print(f"    W2: {self.W2.shape} = {self.W2.size} parameters")
        print(f"    b2: {self.b2.shape} = {self.b2.size} parameters")
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass: compute the output of the network.
        
        This is where VECTORS flow through and get transformed by WEIGHTS.
        
        Args:
            X: Input data, shape [batch_size, input_size]
               e.g., [4, 2] means 4 samples, each with 2 features
        
        Returns:
            Output predictions, shape [batch_size, output_size]
        """
        # Step 1: Linear transformation (matrix multiply + bias)
        # X @ W1: [batch, 2] @ [2, 16] = [batch, 16]
        # Then add bias b1: [batch, 16] + [16] = [batch, 16]
        self.z1 = X @ self.W1 + self.b1
        
        # Step 2: Activation function (tanh)
        # This adds non-linearity - without it, stacking layers would be pointless
        # tanh squashes values to range [-1, 1]
        self.a1 = np.tanh(self.z1)
        
        # Step 3: Second linear transformation
        # a1 @ W2: [batch, 16] @ [16, 1] = [batch, 1]
        self.z2 = self.a1 @ self.W2 + self.b2
        
        # Step 4: Sigmoid activation for output (squashes to [0, 1])
        # Good for binary classification (predicting 0 or 1)
        self.output = 1 / (1 + np.exp(-self.z2))
        
        # Store input for backward pass
        self.X = X
        
        return self.output
    
    def backward(self, y_true: np.ndarray, learning_rate: float = 0.1):
        """
        Backward pass: compute gradients and update weights.
        
        This is the magic of neural networks - we figure out how to adjust
        each parameter to reduce the error.
        
        The math (chain rule from calculus):
            ∂Loss/∂W2 = ∂Loss/∂output × ∂output/∂z2 × ∂z2/∂W2
        
        Don't worry if the math is confusing - the intuition is:
            "How much does changing this weight affect the final error?"
        """
        batch_size = y_true.shape[0]
        
        # ----- Gradients for Layer 2 -----
        
        # Error at output: how wrong were we?
        # For binary cross-entropy + sigmoid, the gradient simplifies nicely
        dz2 = self.output - y_true  # Shape: [batch, 1]
        
        # Gradient for W2: how much does each weight contribute to error?
        # dW2 = a1.T @ dz2 (average over batch)
        dW2 = (self.a1.T @ dz2) / batch_size  # Shape: [16, 1]
        
        # Gradient for b2: sum of errors (average over batch)
        db2 = np.sum(dz2, axis=0) / batch_size  # Shape: [1]
        
        # ----- Gradients for Layer 1 -----
        
        # Propagate error back through W2
        da1 = dz2 @ self.W2.T  # Shape: [batch, 16]
        
        # Propagate through tanh activation
        # Derivative of tanh(x) is 1 - tanh(x)²
        dz1 = da1 * (1 - self.a1 ** 2)  # Shape: [batch, 16]
        
        # Gradient for W1
        dW1 = (self.X.T @ dz1) / batch_size  # Shape: [2, 16]
        
        # Gradient for b1
        db1 = np.sum(dz1, axis=0) / batch_size  # Shape: [16]
        
        # ----- Update parameters (gradient descent) -----
        # Move each parameter in the direction that reduces loss
        # The learning rate controls how big of a step we take
        
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1


# ==============================================================================
# PART 3: Training on XOR Problem
# ==============================================================================

print("\n" + "=" * 70)
print("PART 3: Training on XOR Problem")
print("=" * 70)

# XOR is a classic test for neural networks
# A single layer (perceptron) CANNOT learn XOR
# But a network with a hidden layer CAN

# Input data: 4 samples, each with 2 features
X = np.array([
    [0, 0],  # Sample 1: both inputs 0
    [0, 1],  # Sample 2: first 0, second 1
    [1, 0],  # Sample 3: first 1, second 0
    [1, 1],  # Sample 4: both inputs 1
])

# Target outputs: XOR of the two inputs
# XOR = "exclusive or" = true if inputs are different
y = np.array([
    [0],  # 0 XOR 0 = 0
    [1],  # 0 XOR 1 = 1
    [1],  # 1 XOR 0 = 1
    [0],  # 1 XOR 1 = 0
])

print("\n  XOR Truth Table:")
print("  Input 1 | Input 2 | Output")
print("  --------|---------|-------")
for i in range(4):
    print(f"     {X[i, 0]}    |    {X[i, 1]}    |    {y[i, 0]}")

# Create the network
print("\n  Creating neural network...")
net = NeuralNetwork(input_size=2, hidden_size=16, output_size=1)

# Training loop
print("\n  Training...")
num_epochs = 10000
print_every = 2000

for epoch in range(num_epochs):
    # Forward pass: compute predictions
    predictions = net.forward(X)
    
    # Compute loss (binary cross-entropy)
    # Loss measures how wrong our predictions are
    # Lower loss = better predictions
    epsilon = 1e-15  # Small number to avoid log(0)
    loss = -np.mean(
        y * np.log(predictions + epsilon) + 
        (1 - y) * np.log(1 - predictions + epsilon)
    )
    
    # Backward pass: compute gradients and update weights
    net.backward(y, learning_rate=1.0)
    
    # Print progress
    if epoch % print_every == 0:
        print(f"    Epoch {epoch:5d} | Loss: {loss:.6f}")

print(f"    Epoch {num_epochs:5d} | Loss: {loss:.6f}")

# Test the trained network
print("\n  Final predictions:")
print("  Input 1 | Input 2 | Target | Prediction | Rounded")
print("  --------|---------|--------|------------|--------")
final_predictions = net.forward(X)
for i in range(4):
    pred = final_predictions[i, 0]
    print(f"     {X[i, 0]}    |    {X[i, 1]}    |    {y[i, 0]}   |   {pred:.4f}    |    {round(pred)}")


# ==============================================================================
# PART 4: Visualizing What the Network Learned
# ==============================================================================

print("\n" + "=" * 70)
print("PART 4: Examining the Learned Parameters")
print("=" * 70)

print("\n  The network learned these weights (first 4 hidden neurons):\n")
print("  W1 (input → hidden), first 4 columns:")
print(f"    Feature 0 weights: {net.W1[0, :4]}")
print(f"    Feature 1 weights: {net.W1[1, :4]}")
print(f"\n  b1 (hidden biases), first 4:")
print(f"    {net.b1[:4]}")
print(f"\n  W2 (hidden → output), first 4 rows:")
print(f"    {net.W2[:4, 0]}")
print(f"\n  b2 (output bias):")
print(f"    {net.b2}")

print("\n" + "=" * 70)
print("KEY TAKEAWAYS")
print("=" * 70)
print("""
1. PARAMETERS are just matrices of numbers (W1, b1, W2, b2)
   - They start random and get adjusted during training
   - They're what gets saved when you save a model

2. VECTORS are the data flowing through
   - Input X is a vector (or batch of vectors)
   - Each layer transforms vectors using matrix multiplication

3. FORWARD PASS: data flows through, getting transformed
   - input → (matrix multiply + bias + activation) → hidden
   - hidden → (matrix multiply + bias + activation) → output

4. BACKWARD PASS: gradients flow back, adjusting weights
   - Compare prediction to target (compute loss)
   - Figure out how each weight contributed to the error
   - Nudge weights in the direction that reduces error

5. TRAINING is just doing forward + backward many times
   - Each iteration, the weights get a little better
   - Eventually, the network learns the pattern
""")

print("\nNext: Run 02_pytorch_basics.py to see how PyTorch automates this!")
