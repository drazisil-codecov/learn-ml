"""
================================================================================
02_pytorch_basics.py - Understanding PyTorch Fundamentals
================================================================================

PyTorch automates the tedious parts of neural networks:
- Automatic differentiation (no manual gradient math!)
- GPU acceleration
- Pre-built layers and optimizers

This file shows how PyTorch relates to what we built from scratch.

KEY CONCEPTS COVERED:
1. Tensors (PyTorch's version of NumPy arrays)
2. Automatic differentiation (autograd)
3. Parameters and the nn.Module class
4. The training loop with PyTorch

================================================================================
"""

import torch
import torch.nn as nn
import numpy as np

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)


# ==============================================================================
# PART 1: Tensors - PyTorch's Arrays
# ==============================================================================

print("=" * 70)
print("PART 1: Tensors - PyTorch's Arrays")
print("=" * 70)

# Tensors are like NumPy arrays, but with superpowers:
# - Can run on GPU
# - Can track gradients automatically

# Create a tensor from a Python list
tensor_from_list = torch.tensor([1.0, 2.0, 3.0, 4.0])
print(f"\nTensor from list: {tensor_from_list}")
print(f"  Shape: {tensor_from_list.shape}")
print(f"  Data type: {tensor_from_list.dtype}")

# Create a tensor from NumPy (common operation)
numpy_array = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
tensor_from_numpy = torch.from_numpy(numpy_array)
print(f"\nTensor from NumPy:\n{tensor_from_numpy}")

# Create random tensor (like np.random.randn)
random_tensor = torch.randn(3, 4)  # 3 rows, 4 columns
print(f"\nRandom tensor (3x4):\n{random_tensor}")

# Matrix multiplication (same as NumPy's @)
A = torch.randn(2, 3)
B = torch.randn(3, 4)
C = A @ B  # or torch.matmul(A, B)
print(f"\nMatrix multiplication: {A.shape} @ {B.shape} = {C.shape}")


# ==============================================================================
# PART 2: Automatic Differentiation (Autograd)
# ==============================================================================

print("\n" + "=" * 70)
print("PART 2: Automatic Differentiation (Autograd)")
print("=" * 70)

print("""
In 01_numpy_from_scratch.py, we manually computed gradients.
That was tedious and error-prone!

PyTorch's autograd does this automatically:
- Track all operations on tensors
- Compute gradients with .backward()
""")

# Create a tensor that requires gradients
# This tells PyTorch: "track operations on this tensor"
x = torch.tensor([2.0, 3.0], requires_grad=True)
print(f"\nInput tensor x: {x}")
print(f"  requires_grad: {x.requires_grad}")

# Perform some operations
y = x ** 2          # Square each element: [4.0, 9.0]
z = y.sum()         # Sum them: 13.0
print(f"\ny = x²: {y}")
print(f"z = sum(y): {z}")

# Compute gradients!
# This computes dz/dx for each element of x
z.backward()

# The gradient is stored in x.grad
print(f"\nGradient dz/dx: {x.grad}")
print(f"  (This is 2*x = 2*[2, 3] = [4, 6])")
print(f"  PyTorch computed this automatically!")


# ==============================================================================
# PART 3: Parameters with nn.Module
# ==============================================================================

print("\n" + "=" * 70)
print("PART 3: Parameters with nn.Module")
print("=" * 70)

print("""
nn.Module is PyTorch's base class for neural networks.
It handles:
- Tracking all parameters (weights and biases)
- Moving model to GPU/CPU
- Saving/loading models
""")


class SimpleNetwork(nn.Module):
    """
    Same architecture as our NumPy network:
    Input (2) → Hidden (16) → Output (1)
    
    But now PyTorch handles the gradient computation!
    """
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()  # Always call parent's __init__
        
        # nn.Linear is a fully connected layer
        # It contains PARAMETERS: weight matrix and bias vector
        # Equivalent to: output = input @ weight.T + bias
        
        self.layer1 = nn.Linear(input_size, hidden_size)
        # layer1.weight: shape [hidden_size, input_size] = [16, 2]
        # layer1.bias: shape [hidden_size] = [16]
        
        self.layer2 = nn.Linear(hidden_size, output_size)
        # layer2.weight: shape [output_size, hidden_size] = [1, 16]
        # layer2.bias: shape [output_size] = [1]
        
        # Activation functions (no parameters)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass - same logic as NumPy version, but cleaner!
        """
        # Layer 1: linear + tanh
        x = self.layer1(x)   # Linear transformation
        x = self.tanh(x)      # Non-linearity
        
        # Layer 2: linear + sigmoid
        x = self.layer2(x)   # Linear transformation
        x = self.sigmoid(x)   # Squash to [0, 1]
        
        return x


# Create the model
print("\n  Creating model...")
model = SimpleNetwork(input_size=2, hidden_size=16, output_size=1)

# PyTorch tracks all parameters automatically!
print("\n  Model parameters:")
total_params = 0
for name, param in model.named_parameters():
    print(f"    {name}: shape {param.shape}, {param.numel()} parameters")
    total_params += param.numel()
print(f"\n  Total parameters: {total_params}")

# We can access parameters directly
print(f"\n  layer1.weight (first 4 hidden neurons):")
print(f"    {model.layer1.weight.data[:4, :]}")


# ==============================================================================
# PART 4: Training Loop with PyTorch
# ==============================================================================

print("\n" + "=" * 70)
print("PART 4: Training Loop with PyTorch")
print("=" * 70)

# Same XOR problem
X = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
])

y = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0],
])

# Create fresh model
model = SimpleNetwork(input_size=2, hidden_size=16, output_size=1)

# Loss function: Binary Cross Entropy
# Same as what we computed manually, but PyTorch provides it
criterion = nn.BCELoss()

# Optimizer: Stochastic Gradient Descent
# This handles the weight updates for us!
# learning_rate = how big of a step to take
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

print("\n  Training with PyTorch...")
print("  (Compare how much simpler this is than NumPy!)\n")

num_epochs = 10000
print_every = 2000

for epoch in range(num_epochs):
    # ----- Forward pass -----
    predictions = model(X)  # Calls model.forward(X)
    
    # ----- Compute loss -----
    loss = criterion(predictions, y)
    
    # ----- Backward pass -----
    optimizer.zero_grad()  # Reset gradients from previous iteration
    loss.backward()        # Compute gradients (autograd magic!)
    
    # ----- Update parameters -----
    optimizer.step()       # Apply gradients to parameters
    
    # Print progress
    if epoch % print_every == 0:
        print(f"    Epoch {epoch:5d} | Loss: {loss.item():.6f}")

print(f"    Epoch {num_epochs:5d} | Loss: {loss.item():.6f}")

# Test the trained model
print("\n  Final predictions:")
print("  Input 1 | Input 2 | Target | Prediction | Rounded")
print("  --------|---------|--------|------------|--------")

# model.eval() puts model in evaluation mode (disables dropout, etc.)
model.eval()

# torch.no_grad() disables gradient tracking (faster, uses less memory)
with torch.no_grad():
    final_predictions = model(X)
    for i in range(4):
        pred = final_predictions[i, 0].item()
        print(f"     {X[i, 0]:.0f}    |    {X[i, 1]:.0f}    |   {y[i, 0]:.0f}    |   {pred:.4f}    |    {round(pred)}")


# ==============================================================================
# PART 5: Inspecting Gradients
# ==============================================================================

print("\n" + "=" * 70)
print("PART 5: Inspecting Gradients")
print("=" * 70)

print("""
After loss.backward(), each parameter has a .grad attribute
containing ∂loss/∂parameter.

Let's see what gradients look like during training:
""")

# Do one forward-backward pass
model.train()
predictions = model(X)
loss = criterion(predictions, y)
optimizer.zero_grad()
loss.backward()

print("  Gradients after one backward pass:")
for name, param in model.named_parameters():
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        print(f"    {name}: gradient norm = {grad_norm:.6f}")


# ==============================================================================
# PART 6: Saving and Loading Models
# ==============================================================================

print("\n" + "=" * 70)
print("PART 6: Saving and Loading Models")
print("=" * 70)

print("""
When you save a model, you're saving the PARAMETERS (state_dict).
The architecture (code) is separate.
""")

# Save model parameters
torch.save(model.state_dict(), 'model_checkpoint.pt')
print("  Saved model to 'model_checkpoint.pt'")

# Look at what's in the state dict
state_dict = model.state_dict()
print("\n  Contents of state_dict:")
for key, value in state_dict.items():
    print(f"    {key}: {value.shape}")

# Load into a new model
new_model = SimpleNetwork(input_size=2, hidden_size=16, output_size=1)
new_model.load_state_dict(torch.load('model_checkpoint.pt', weights_only=True))
print("\n  Loaded weights into new model!")

# Verify it works the same
with torch.no_grad():
    new_predictions = new_model(X)
    print(f"\n  New model predictions match: {torch.allclose(final_predictions, new_predictions)}")

# Clean up
import os
os.remove('model_checkpoint.pt')


print("\n" + "=" * 70)
print("KEY TAKEAWAYS")
print("=" * 70)
print("""
1. TENSORS are like NumPy arrays with gradient tracking
   - Create with torch.tensor() or torch.randn()
   - Use requires_grad=True to track gradients

2. AUTOGRAD computes gradients automatically
   - Call .backward() on a scalar loss
   - Gradients appear in tensor.grad

3. nn.Module is the base class for networks
   - Parameters are tracked automatically
   - Use .parameters() to iterate over them

4. THE TRAINING LOOP:
   predictions = model(X)           # Forward pass
   loss = criterion(predictions, y) # Compute loss
   optimizer.zero_grad()            # Reset gradients
   loss.backward()                  # Compute gradients
   optimizer.step()                 # Update parameters

5. SAVE/LOAD with state_dict()
   - torch.save(model.state_dict(), 'path.pt')
   - model.load_state_dict(torch.load('path.pt'))
""")

print("\nNext: Run 03_tiny_language_model.py to build an actual language model!")
