"""
================================================================================
04_transformer.py - Understanding the Transformer Architecture
================================================================================

The Transformer is THE architecture behind modern LLMs (GPT, Claude, LLaMA).

Key innovation: ATTENTION mechanism
- Instead of processing sequentially (like LSTM)
- Each token can "attend" to any other token directly
- Enables parallelization and captures long-range dependencies

This file builds a minimal transformer from scratch.

KEY CONCEPTS COVERED:
1. Self-Attention (how tokens communicate)
2. Multi-Head Attention (multiple attention patterns)
3. Position Encoding (how the model knows word order)
4. The full Transformer block

================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

torch.manual_seed(42)
np.random.seed(42)


# ==============================================================================
# PART 1: Understanding Self-Attention
# ==============================================================================

print("=" * 70)
print("PART 1: Understanding Self-Attention")
print("=" * 70)

print("""
SELF-ATTENTION allows each token to "look at" other tokens.

The key insight: for each token, we compute:
1. Query (Q): "What am I looking for?"
2. Key (K): "What do I contain?"
3. Value (V): "What information do I provide?"

Attention = softmax(Q @ K.T / sqrt(d)) @ V

This means: each token asks a question (Q), other tokens provide
answers (K), and attention determines which answers are relevant.
""")


def simple_attention(query, key, value, mask=None):
    """
    Compute attention scores and weighted values.
    
    Args:
        query: What each token is looking for [batch, seq, d_k]
        key: What each token contains [batch, seq, d_k]
        value: Information each token provides [batch, seq, d_v]
        mask: Optional mask for causal attention
    
    Returns:
        output: Weighted combination of values [batch, seq, d_v]
        attention_weights: How much each token attends to others [batch, seq, seq]
    """
    # Dimension of keys (for scaling)
    d_k = query.shape[-1]
    
    # Step 1: Compute attention scores
    # Q @ K.T gives a [seq, seq] matrix of "similarity" scores
    # Entry [i, j] = how much token i should attend to token j
    scores = torch.matmul(query, key.transpose(-2, -1))
    
    # Step 2: Scale by sqrt(d_k) to prevent softmax saturation
    # Without scaling, large d_k leads to extreme softmax values
    scores = scores / math.sqrt(d_k)
    
    # Step 3: Apply mask (for causal/autoregressive models)
    # We don't want tokens to attend to future tokens!
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    # Step 4: Softmax to get probabilities
    # Each row sums to 1 (probability distribution over which tokens to attend to)
    attention_weights = F.softmax(scores, dim=-1)
    
    # Step 5: Weighted sum of values
    # Each token's output is a weighted combination of all value vectors
    output = torch.matmul(attention_weights, value)
    
    return output, attention_weights


# Demonstrate attention
print("\n  Demonstrating attention with a simple example:")
print("  3 tokens, embedding dimension 4\n")

# Create example token embeddings (these would come from embedding layer)
tokens = torch.tensor([
    [[1.0, 0.0, 0.0, 0.0],   # Token 0: "The"
     [0.0, 1.0, 0.0, 0.0],   # Token 1: "cat"
     [0.0, 0.0, 1.0, 0.0]],  # Token 2: "sat"
])  # Shape: [1, 3, 4] (batch=1, seq=3, d=4)

# For simplicity, use same vectors as Q, K, V
# (In practice, we learn separate projections)
output, weights = simple_attention(tokens, tokens, tokens)

print("  Attention weights (which tokens attend to which):")
print(f"  {weights[0]}")
print("\n  Interpretation:")
print("  - Row 0: how much 'The' attends to ['The', 'cat', 'sat']")
print("  - Row 1: how much 'cat' attends to ['The', 'cat', 'sat']")
print("  - Row 2: how much 'sat' attends to ['The', 'cat', 'sat']")


# ==============================================================================
# PART 2: Causal (Masked) Attention
# ==============================================================================

print("\n" + "=" * 70)
print("PART 2: Causal (Masked) Attention")
print("=" * 70)

print("""
For AUTOREGRESSIVE models (like GPT), tokens can only attend to
PREVIOUS tokens (not future ones).

Why? During generation, future tokens don't exist yet!

We use a CAUSAL MASK:
    [1, 0, 0]    Token 0 can only see itself
    [1, 1, 0]    Token 1 can see tokens 0-1
    [1, 1, 1]    Token 2 can see tokens 0-2
""")


def create_causal_mask(seq_length: int) -> torch.Tensor:
    """
    Create a lower-triangular mask for causal attention.
    
    Returns a mask where mask[i][j] = 1 if i >= j (can attend), else 0
    """
    mask = torch.tril(torch.ones(seq_length, seq_length))
    return mask


# Demonstrate causal attention
print("\n  Causal mask for sequence length 4:")
mask = create_causal_mask(4)
print(mask)

# Apply causal attention
tokens = torch.randn(1, 4, 8)  # 4 tokens, 8 dimensions
output, weights = simple_attention(tokens, tokens, tokens, mask)

print("\n  Attention weights with causal mask:")
print(weights[0].round(decimals=2))
print("\n  Note: upper triangle is 0 (no attending to future)")


# ==============================================================================
# PART 3: Multi-Head Attention
# ==============================================================================

print("\n" + "=" * 70)
print("PART 3: Multi-Head Attention")
print("=" * 70)

print("""
MULTI-HEAD attention runs multiple attention operations in parallel.

Why? Different heads can learn different types of relationships:
- Head 1: might learn syntactic relationships (subject-verb)
- Head 2: might learn semantic relationships (word similarity)
- Head 3: might learn positional patterns

Each head has its own Q, K, V projections (PARAMETERS).
""")


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module.
    
    Projects inputs to Q, K, V for each head, applies attention,
    then concatenates and projects back.
    """
    
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # Dimension per head
        
        # Linear projections for Q, K, V (these are PARAMETERS)
        # Each projection: d_model → d_model, but we'll split into heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Output projection
        self.W_o = nn.Linear(d_model, d_model)
        
        print(f"    Created MultiHeadAttention: d_model={d_model}, n_heads={n_heads}")
        print(f"    Parameters per head: {self.d_k}")
        total_params = sum(p.numel() for p in self.parameters())
        print(f"    Total parameters: {total_params}")
    
    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch_size, seq_length, _ = x.shape
        
        # Step 1: Project to Q, K, V
        Q = self.W_q(x)  # [batch, seq, d_model]
        K = self.W_k(x)
        V = self.W_v(x)
        
        # Step 2: Reshape to separate heads
        # [batch, seq, d_model] → [batch, n_heads, seq, d_k]
        Q = Q.view(batch_size, seq_length, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_length, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_length, self.n_heads, self.d_k).transpose(1, 2)
        
        # Step 3: Compute attention for all heads in parallel
        # Scores: [batch, n_heads, seq, seq]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attention_weights = F.softmax(scores, dim=-1)
        
        # Apply attention to values
        # [batch, n_heads, seq, d_k]
        attention_output = torch.matmul(attention_weights, V)
        
        # Step 4: Concatenate heads
        # [batch, n_heads, seq, d_k] → [batch, seq, d_model]
        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.view(batch_size, seq_length, self.d_model)
        
        # Step 5: Final projection
        output = self.W_o(attention_output)
        
        return output


# Demonstrate multi-head attention
print("\n  Creating Multi-Head Attention:")
mha = MultiHeadAttention(d_model=64, n_heads=4)

# Test it
x = torch.randn(2, 10, 64)  # batch=2, seq=10, d_model=64
output = mha(x, mask=create_causal_mask(10))
print(f"\n  Input shape: {x.shape}")
print(f"  Output shape: {output.shape}")


# ==============================================================================
# PART 4: Position Encoding
# ==============================================================================

print("\n" + "=" * 70)
print("PART 4: Position Encoding")
print("=" * 70)

print("""
PROBLEM: Attention treats input as a SET, not a SEQUENCE!
    "The cat sat" and "sat cat The" look the same to attention.

SOLUTION: Add position information to embeddings.

Two approaches:
1. Learned embeddings: train a position embedding table (like GPT-2)
2. Sinusoidal encoding: use sine/cosine waves (original transformer)
""")


class PositionalEncoding(nn.Module):
    """
    Adds positional information to token embeddings.
    
    Uses sinusoidal encoding: different frequencies for different dimensions.
    This allows the model to learn relative positions.
    """
    
    def __init__(self, d_model: int, max_seq_length: int = 512):
        super().__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_seq_length, d_model)
        
        # Position indices: [0, 1, 2, ..., max_seq_length-1]
        position = torch.arange(0, max_seq_length).unsqueeze(1).float()
        
        # Dimension indices for the formula
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )
        
        # Apply sin to even indices, cos to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter, but saved with model)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings."""
        seq_length = x.shape[1]
        # Add positional encoding (broadcasting handles batch dimension)
        return x + self.pe[:, :seq_length, :]


# Demonstrate positional encoding
print("\n  Positional encoding for d_model=32, first 8 positions:")
pe = PositionalEncoding(d_model=32)
print(f"  Shape: {pe.pe.shape}")
print(f"\n  First few positions and dimensions:")
print(pe.pe[0, :4, :8].round(decimals=2))


# ==============================================================================
# PART 5: The Full Transformer Block
# ==============================================================================

print("\n" + "=" * 70)
print("PART 5: The Full Transformer Block")
print("=" * 70)

print("""
A TRANSFORMER BLOCK consists of:
    1. Multi-Head Attention (with residual connection + layer norm)
    2. Feed-Forward Network (with residual connection + layer norm)

The FEED-FORWARD network expands then contracts:
    d_model → 4*d_model → d_model

RESIDUAL CONNECTIONS add input to output: output = layer(x) + x
This helps gradients flow during training.

LAYER NORM normalizes activations, stabilizing training.
""")


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.
    
    Applied independently to each position (token).
    Expands to larger dimension, applies non-linearity, contracts back.
    """
    
    def __init__(self, d_model: int, d_ff: int | None = None):
        super().__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model  # Standard expansion factor
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.activation = nn.GELU()  # Smoother than ReLU, used in GPT-2+
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expand, activate, contract
        return self.linear2(self.activation(self.linear1(x)))


class TransformerBlock(nn.Module):
    """
    A single Transformer block.
    
    Pre-norm architecture (norm before attention/ff, like GPT-2):
        x → LayerNorm → Attention → + → LayerNorm → FeedForward → + →
            └────────────────────────┘   └─────────────────────────┘
                  residual                        residual
    """
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None):
        super().__init__()
        
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        total_params = sum(p.numel() for p in self.parameters())
        print(f"    TransformerBlock total parameters: {total_params:,}")
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # Attention with residual
        attn_output = self.attention(self.norm1(x), mask)
        x = x + attn_output
        
        # Feed-forward with residual
        ff_output = self.ff(self.norm2(x))
        x = x + ff_output
        
        return x


# ==============================================================================
# PART 6: Complete Transformer Language Model
# ==============================================================================

print("\n" + "=" * 70)
print("PART 6: Complete Transformer Language Model")
print("=" * 70)


class TransformerLM(nn.Module):
    """
    A complete Transformer Language Model.
    
    Architecture:
        Token IDs → Embedding + PositionalEncoding → N × TransformerBlock → Linear → Logits
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        max_seq_length: int = 256,
    ):
        super().__init__()
        
        self.d_model = d_model
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_seq_length)
        
        # Stack of transformer blocks
        print(f"\n  Creating {n_layers} Transformer blocks:")
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads) for _ in range(n_layers)
        ])
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)
        
        # Output projection to vocabulary
        self.output = nn.Linear(d_model, vocab_size)
        
        # Calculate total parameters
        total_params = sum(p.numel() for p in self.parameters())
        print(f"\n  Total model parameters: {total_params:,}")
        
        # Estimate memory usage
        param_bytes = total_params * 4  # float32 = 4 bytes
        print(f"  Memory for parameters: {param_bytes / 1e6:.2f} MB")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Token IDs [batch, seq_length]
        
        Returns:
            logits: [batch, seq_length, vocab_size]
        """
        seq_length = x.shape[1]
        
        # Create causal mask
        mask = create_causal_mask(seq_length).to(x.device)
        
        # Token embeddings + position encoding
        x = self.token_embedding(x)
        x = self.pos_encoding(x)
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x, mask)
        
        # Final norm and output projection
        x = self.final_norm(x)
        logits = self.output(x)
        
        return logits
    
    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 50,
        temperature: float = 0.8,
    ) -> list[int]:
        """Generate tokens autoregressively."""
        self.eval()
        tokens = list(prompt_tokens)
        
        for _ in range(max_new_tokens):
            # Get last max_seq_length tokens
            x = torch.tensor([tokens[-256:]])
            
            # Forward pass
            logits = self(x)
            
            # Get logits for last position
            next_token_logits = logits[0, -1, :] / temperature
            
            # Sample
            probs = F.softmax(next_token_logits, dim=0)
            next_token = torch.multinomial(probs, 1).item()
            
            tokens.append(next_token)
        
        return tokens


# Create the model
print("\n  Creating Transformer Language Model:")
model = TransformerLM(
    vocab_size=100,  # Small vocabulary for demo
    d_model=128,
    n_heads=4,
    n_layers=4,
)


# ==============================================================================
# PART 7: The Parameter Count Formula
# ==============================================================================

print("\n" + "=" * 70)
print("PART 7: Understanding Parameter Counts")
print("=" * 70)

print("""
For a Transformer with:
    - d_model = embedding dimension
    - n_heads = number of attention heads
    - n_layers = number of transformer blocks
    - vocab_size = vocabulary size
    - d_ff = feed-forward dimension (usually 4 × d_model)

PARAMETERS PER LAYER:
    Attention:
        W_q, W_k, W_v, W_o: 4 × (d_model × d_model) = 4 × d_model²
    
    Feed-Forward:
        Linear1: d_model × d_ff = d_model × 4 × d_model = 4 × d_model²
        Linear2: d_ff × d_model = 4 × d_model²
    
    Layer Norms: 4 × d_model (negligible)
    
    Per layer total: ~12 × d_model²

TOTAL MODEL:
    Embedding: vocab_size × d_model
    Layers: n_layers × 12 × d_model²
    Output: d_model × vocab_size

ROUGH FORMULA:
    params ≈ 12 × n_layers × d_model²
""")

# Let's verify with our model
d_model = 128
n_layers = 4
vocab_size = 100

embedding_params = vocab_size * d_model
layer_params = 12 * d_model * d_model * n_layers
output_params = d_model * vocab_size

estimated = embedding_params + layer_params + output_params
actual = sum(p.numel() for p in model.parameters())

print(f"\n  For our model (d_model={d_model}, n_layers={n_layers}):")
print(f"    Embedding params:  {embedding_params:,}")
print(f"    Layer params:      {layer_params:,}")
print(f"    Output params:     {output_params:,}")
print(f"    Estimated total:   {estimated:,}")
print(f"    Actual total:      {actual:,}")
print(f"    Difference: {abs(estimated - actual):,} (from layer norms, biases)")


# ==============================================================================
# REAL-WORLD SCALE
# ==============================================================================

print("\n" + "=" * 70)
print("REAL-WORLD SCALE")
print("=" * 70)

print("""
How this scales to real models:

MODEL           | d_model | n_layers | n_heads | ~Parameters
----------------|---------|----------|---------|-------------
GPT-2 Small     |   768   |    12    |   12    |   117M
GPT-2 Medium    |  1024   |    24    |   16    |   345M
GPT-2 Large     |  1280   |    36    |   20    |   762M
GPT-2 XL        |  1600   |    48    |   25    |   1.5B
GPT-3           |  12288  |    96    |   96    |   175B
LLaMA 2 7B      |  4096   |    32    |   32    |   7B
LLaMA 2 70B     |  8192   |    80    |   64    |   70B

The architecture is essentially the same - just scaled up!
""")


print("\n" + "=" * 70)
print("KEY TAKEAWAYS")
print("=" * 70)
print("""
1. ATTENTION lets each token "look at" other tokens
   - Query: what am I looking for?
   - Key: what do I contain?
   - Value: what information do I provide?
   - Attention = softmax(Q @ K.T / sqrt(d)) @ V

2. CAUSAL MASK prevents looking at future tokens
   - Essential for autoregressive generation
   - Lower triangular matrix of 1s

3. MULTI-HEAD runs multiple attention patterns in parallel
   - Each head can learn different relationships
   - Heads are concatenated and projected

4. POSITION ENCODING tells the model about word order
   - Sinusoidal or learned embeddings
   - Added to token embeddings

5. TRANSFORMER BLOCK = Attention + FeedForward + Residuals + LayerNorm
   - Stack N of these for a full model
   - Parameters ≈ 12 × n_layers × d_model²

6. SCALING: Real LLMs are just this architecture made bigger!
   - More layers, larger d_model, bigger vocabulary
   - Same fundamental operations
""")

print("\n🎉 Congratulations! You now understand the core of modern LLMs!")
print("   Check out nanoGPT to train a real model: github.com/karpathy/nanoGPT")
