# Learn ML: Build Neural Networks from Scratch

A hands-on tutorial for understanding how language models work by building them yourself.

## Core Concepts

### Parameters vs Vectors: The Key Distinction

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        THE EMBEDDING MATRIX                                  │
│                   (This is STORED in the model file)                        │
│                   (These numbers are PARAMETERS/WEIGHTS)                     │
│                                                                             │
│   vocab_size=5, embedding_dim=4                                             │
│                                                                             │
│   Token "a" (ID 0): [ 0.12, -0.45,  0.78,  0.33]  ← row 0                  │
│   Token "b" (ID 1): [ 0.56,  0.23, -0.11,  0.89]  ← row 1                  │
│   Token "c" (ID 2): [-0.34,  0.67,  0.45, -0.22]  ← row 2                  │
│   Token "d" (ID 3): [ 0.91, -0.12,  0.33,  0.77]  ← row 3                  │
│   Token "e" (ID 4): [-0.55,  0.44,  0.22, -0.11]  ← row 4                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │  AT RUNTIME:
                                    │  Input: "cab" → Token IDs: [2, 0, 1]
                                    │  Look up rows 2, 0, 1 from the matrix
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         THE INPUT VECTORS                                    │
│                    (These FLOW through the network)                         │
│                    (Created fresh for each input)                           │
│                                                                             │
│   Position 0 ("c"): [-0.34,  0.67,  0.45, -0.22]  ← copied from row 2      │
│   Position 1 ("a"): [ 0.12, -0.45,  0.78,  0.33]  ← copied from row 1      │
│   Position 2 ("b"): [ 0.56,  0.23, -0.11,  0.89]  ← copied from row 0      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │  These vectors now get TRANSFORMED
                                    │  by more weight matrices (more parameters)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         WEIGHT MATRIX (Layer 1)                             │
│                   (Also STORED - also PARAMETERS)                           │
│                                                                             │
│   Shape: [4, 8] = 32 parameters                                             │
│   [[ 0.1,  0.2, -0.1, ...],                                                │
│    [-0.3,  0.4,  0.2, ...],                                                │
│    [ 0.5, -0.1,  0.3, ...],                                                │
│    [-0.2,  0.3, -0.4, ...]]                                                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │  Matrix multiply: input_vectors @ weights
                                    │  [3, 4] @ [4, 8] = [3, 8]
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      TRANSFORMED VECTORS                                     │
│                 (New vectors, still flowing through)                        │
│                                                                             │
│   Position 0: [0.23, -0.11, 0.45, 0.67, -0.33, 0.12, 0.89, -0.55]          │
│   Position 1: [0.11, -0.22, 0.33, 0.44, -0.55, 0.66, 0.77, -0.88]          │
│   Position 2: [0.44, -0.33, 0.22, 0.11, -0.66, 0.55, 0.44, -0.33]          │
│                                                                             │
│   ... and this continues through many layers ...                            │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Summary

| Term | Stored in model? | Changes per input? | What is it? |
|------|------------------|-------------------|-------------|
| **Parameters/Weights** | ✅ Yes | ❌ No (fixed after training) | The learned numbers |
| **Vectors/Activations** | ❌ No | ✅ Yes (computed fresh) | Data flowing through |

## Project Structure

```
learn-ml/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── 01_numpy_from_scratch.py     # Neural net with just NumPy (no frameworks)
├── 02_pytorch_basics.py         # Introduction to PyTorch tensors/autograd
├── 03_tiny_language_model.py    # Character-level language model
├── 04_transformer.py            # Minimal transformer implementation
├── 05_attention_explained.py    # ELI5 explanation of embeddings & attention
├── 06_tokenization_deep_dive.py # How words become numbers (vocabulary, subwords)
└── 07_build_an_agent.py         # Build your own agent with tool use
```

## Getting Started

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/learn-ml.git
cd learn-ml

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .

# Run each file in order
python 01_numpy_from_scratch.py
python 02_pytorch_basics.py
python 03_tiny_language_model.py
python 04_transformer.py
python 05_attention_explained.py
python 06_tokenization_deep_dive.py
```

### For the Agent Demo (07_build_an_agent.py)

```bash
# Install Ollama from https://ollama.ai
# Then pull a model that supports tools:
ollama pull llama3.1

# Make sure Ollama is running:
ollama serve

# Run the agent demo:
python 07_build_an_agent.py
```

## Learning Resources

### Video Courses (Highly Recommended)

1. **[Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)** by Andrej Karpathy
   - The gold standard for learning deep learning from scratch
   - Builds everything step by step, no magic
   - Covers: backprop, language models, transformers, GPT

2. **[3Blue1Brown: Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)**
   - Beautiful visualizations of how neural networks work
   - Great for building intuition

### Code Repositories

1. **[makemore](https://github.com/karpathy/makemore)** by Andrej Karpathy
   - Builds character-level language models step by step
   - Goes from bigrams → MLPs → RNNs → Transformers

2. **[nanoGPT](https://github.com/karpathy/nanoGPT)** by Andrej Karpathy
   - Minimal GPT implementation (~300 lines of core code)
   - Can train on Shakespeare, code, etc.

3. **[minGPT](https://github.com/karpathy/minGPT)** by Andrej Karpathy
   - Clean, readable GPT implementation
   - Great for understanding the architecture

4. **[llm.c](https://github.com/karpathy/llm.c)** by Andrej Karpathy
   - GPT-2 training in pure C/CUDA
   - For when you want to understand the low-level details

### Papers (Readable Ones)

1. **[Attention Is All You Need](https://arxiv.org/abs/1706.03762)** (2017)
   - The transformer paper - surprisingly readable
   - Foundation for GPT, BERT, and all modern LLMs

2. **[Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)** (GPT-3 paper)
   - Shows how scaling transforms capability
   - Introduces in-context learning

3. **[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)** by Jay Alammar
   - Visual walkthrough of the transformer architecture
   - Great companion to the original paper

### Books

1. **[Deep Learning](https://www.deeplearningbook.org/)** by Goodfellow, Bengio, Courville
   - The comprehensive textbook (free online)
   - Mathematical foundations

2. **[Dive into Deep Learning](https://d2l.ai/)**
   - Interactive book with runnable code
   - Covers theory and practice

### Interactive Tools

1. **[TensorFlow Playground](https://playground.tensorflow.org/)**
   - Visualize neural networks training in real-time
   - Great for building intuition

2. **[CNN Explainer](https://poloclub.github.io/cnn-explainer/)**
   - Interactive visualization of convolutional networks

## Key Concepts to Understand

### The Training Loop

```python
for epoch in range(num_epochs):
    # 1. Forward pass: compute predictions
    predictions = model(inputs)
    
    # 2. Compute loss: how wrong are we?
    loss = loss_function(predictions, targets)
    
    # 3. Backward pass: compute gradients
    loss.backward()  # PyTorch computes ∂loss/∂parameter for each parameter
    
    # 4. Update parameters: nudge them to reduce loss
    optimizer.step()  # parameter -= learning_rate * gradient
    
    # 5. Reset gradients for next iteration
    optimizer.zero_grad()
```

### What Each Layer Does

| Layer Type | What It Does | Parameters |
|------------|--------------|------------|
| **Embedding** | Converts token IDs → vectors | vocab_size × embed_dim |
| **Linear/Dense** | Matrix multiply + bias | in_features × out_features + out_features |
| **Attention** | Lets tokens "look at" each other | 3 × (embed_dim × embed_dim) for Q, K, V |
| **LayerNorm** | Normalizes values, stabilizes training | 2 × embed_dim (scale and shift) |
| **Softmax** | Converts scores → probabilities | 0 (no parameters) |

### Parameter Count Formula

For a transformer:
```
params ≈ 12 × n_layers × d_model²
```

Where:
- `n_layers` = number of transformer blocks
- `d_model` = embedding dimension

Example: GPT-2 Small (12 layers, d_model=768)
```
12 × 12 × 768² ≈ 85 million parameters
```

## Next Steps After This Project

1. **Train on real data**: Use nanoGPT to train on Shakespeare, your own writing, or code
2. **Experiment with size**: Try different embedding dimensions, layer counts
3. **Add features**: Implement dropout, learning rate schedules, weight decay
4. **Read model code**: Look at how Hugging Face implements GPT-2, LLaMA
5. **Fine-tune a model**: Use Hugging Face to fine-tune a pre-trained model

---

Happy learning! 🚀
