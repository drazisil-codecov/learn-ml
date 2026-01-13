"""
================================================================================
03_tiny_language_model.py - Build a Character-Level Language Model
================================================================================

Now we build something that actually generates text!

A language model predicts the next character/word given previous ones.
This is the foundation of GPT, Claude, and all modern LLMs.

We'll train on Shakespeare and generate new Shakespeare-like text.

KEY CONCEPTS COVERED:
1. Tokenization (converting text to numbers)
2. Embeddings (converting numbers to vectors)
3. Sequence modeling (predicting next token)
4. Text generation (sampling from the model)

================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np

# Set seeds
torch.manual_seed(42)
np.random.seed(42)


# ==============================================================================
# PART 1: Understanding Tokenization
# ==============================================================================

print("=" * 70)
print("PART 1: Understanding Tokenization")
print("=" * 70)

print("""
Neural networks only understand numbers, not text.
TOKENIZATION converts text → numbers.

For simplicity, we use CHARACTER-LEVEL tokenization:
- Each unique character gets a unique ID
- "hello" → [7, 4, 11, 11, 14]

Real LLMs use SUBWORD tokenization (BPE, SentencePiece):
- Common words stay whole: "hello" → [15496]
- Rare words get split: "indubitably" → [521, 18023, 2]
""")


class CharTokenizer:
    """
    Simple character-level tokenizer.
    
    Converts characters ↔ integers.
    """
    
    def __init__(self, text: str):
        """
        Build vocabulary from text.
        
        Args:
            text: The training text to build vocabulary from
        """
        # Get unique characters, sorted for reproducibility
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        
        # Create mappings
        self.char_to_id = {ch: i for i, ch in enumerate(self.chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(self.chars)}
        
        print(f"  Vocabulary size: {self.vocab_size} characters")
        print(f"  Characters: {''.join(self.chars[:50])}...")
    
    def encode(self, text: str) -> list[int]:
        """Convert text to list of token IDs."""
        return [self.char_to_id[ch] for ch in text]
    
    def decode(self, ids: list[int]) -> str:
        """Convert list of token IDs back to text."""
        return ''.join([self.id_to_char[i] for i in ids])


# Sample text (a bit of Shakespeare)
sample_text = """
ROMEO: But soft, what light through yonder window breaks?
It is the east, and Juliet is the sun.
Arise, fair sun, and kill the envious moon,
Who is already sick and pale with grief.

JULIET: O Romeo, Romeo! wherefore art thou Romeo?
Deny thy father and refuse thy name.
Or, if thou wilt not, be but sworn my love,
And I'll no longer be a Capulet.
"""

print("\n  Creating tokenizer from sample text...")
tokenizer = CharTokenizer(sample_text)

# Demonstrate encoding/decoding
demo_text = "Hello, Romeo!"
encoded = tokenizer.encode(demo_text)
decoded = tokenizer.decode(encoded)
print(f"\n  Demo: '{demo_text}'")
print(f"  Encoded: {encoded}")
print(f"  Decoded: '{decoded}'")


# ==============================================================================
# PART 2: Understanding Embeddings
# ==============================================================================

print("\n" + "=" * 70)
print("PART 2: Understanding Embeddings")
print("=" * 70)

print("""
Token IDs are just integers (0, 1, 2, ...).
But neural networks work with continuous vectors.

EMBEDDING converts each token ID → a vector of numbers.

The embedding layer is a PARAMETER MATRIX:
- Shape: [vocab_size, embedding_dim]
- Each row corresponds to one token's vector

During training, these vectors learn to represent meaning:
- Similar characters get similar vectors
- The network learns what makes characters related
""")

# Let's see how an embedding layer works
vocab_size = 10
embedding_dim = 4

# Create embedding layer (this contains PARAMETERS)
embedding = nn.Embedding(vocab_size, embedding_dim)

print(f"\n  Embedding layer: vocab_size={vocab_size}, embedding_dim={embedding_dim}")
print(f"  Parameters: {vocab_size} × {embedding_dim} = {vocab_size * embedding_dim}")

# The embedding matrix (these are the learned parameters)
print(f"\n  Embedding matrix (the PARAMETERS):")
print(embedding.weight.data)

# Look up embeddings for some token IDs
token_ids = torch.tensor([0, 3, 7])
vectors = embedding(token_ids)

print(f"\n  Looking up tokens {token_ids.tolist()}:")
print(f"  Token 0 → {embedding.weight[0].tolist()}")
print(f"  Token 3 → {embedding.weight[3].tolist()}")
print(f"  Token 7 → {embedding.weight[7].tolist()}")

print(f"\n  This is just a table lookup! The embedding matrix is stored,")
print(f"  and at runtime we look up rows by token ID.")


# ==============================================================================
# PART 3: Building the Language Model
# ==============================================================================

print("\n" + "=" * 70)
print("PART 3: Building the Language Model")
print("=" * 70)


class TinyLanguageModel(nn.Module):
    """
    A simple character-level language model using LSTM.
    
    Architecture:
        Token IDs → Embedding → LSTM → Linear → Next Token Probabilities
    
    The model learns to predict: given previous characters, what comes next?
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # ----- EMBEDDING LAYER -----
        # Converts token IDs to vectors
        # Parameters: vocab_size × embedding_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # ----- LSTM LAYERS -----
        # Processes sequences, maintains "memory" of previous tokens
        # Parameters: ~4 × (embedding_dim × hidden_dim + hidden_dim × hidden_dim)
        # The "4" comes from LSTM having 4 internal gates
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,  # Input shape: [batch, sequence, features]
            dropout=0.1 if num_layers > 1 else 0,
        )
        
        # ----- OUTPUT LAYER -----
        # Converts LSTM hidden state back to vocabulary probabilities
        # Parameters: hidden_dim × vocab_size
        self.output = nn.Linear(hidden_dim, vocab_size)
        
        # Count parameters
        total = sum(p.numel() for p in self.parameters())
        print(f"\n  Model created with {total:,} parameters")
        print(f"    Embedding: {self.embedding.weight.numel():,}")
        lstm_params = sum(p.numel() for p in self.lstm.parameters())
        print(f"    LSTM: {lstm_params:,}")
        print(f"    Output: {self.output.weight.numel() + self.output.bias.numel():,}")
    
    def forward(
        self,
        x: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: Token IDs, shape [batch_size, sequence_length]
            hidden: Previous LSTM hidden state (for generation)
        
        Returns:
            logits: Unnormalized scores for each token, shape [batch, seq, vocab]
            hidden: Updated hidden state
        """
        # Step 1: Convert token IDs to vectors
        # [batch, seq] → [batch, seq, embedding_dim]
        embedded = self.embedding(x)
        
        # Step 2: Process through LSTM
        # LSTM takes in sequence, outputs transformed sequence + hidden state
        # [batch, seq, embedding_dim] → [batch, seq, hidden_dim]
        lstm_out, hidden = self.lstm(embedded, hidden)
        
        # Step 3: Convert to vocabulary scores
        # [batch, seq, hidden_dim] → [batch, seq, vocab_size]
        logits = self.output(lstm_out)
        
        return logits, hidden
    
    def generate(
        self,
        tokenizer: CharTokenizer,
        prompt: str = "",
        max_length: int = 100,
        temperature: float = 0.8,
    ) -> str:
        """
        Generate text character by character.
        
        Args:
            tokenizer: For encoding/decoding text
            prompt: Starting text (optional)
            max_length: How many characters to generate
            temperature: Controls randomness (higher = more random)
        """
        self.eval()  # Set to evaluation mode
        
        # Start with prompt or random character
        if prompt:
            tokens = tokenizer.encode(prompt)
        else:
            tokens = [np.random.randint(0, tokenizer.vocab_size)]
        
        hidden = None
        generated = list(tokens)
        
        with torch.no_grad():  # No gradient tracking during generation
            for _ in range(max_length):
                # Prepare input: just the last token
                x = torch.tensor([[generated[-1]]])
                
                # Get next token probabilities
                logits, hidden = self(x, hidden)
                
                # Apply temperature (higher = more random)
                # Temperature divides logits before softmax
                probs = F.softmax(logits[0, -1] / temperature, dim=0)
                
                # Sample from distribution
                next_token = torch.multinomial(probs, 1).item()
                generated.append(next_token)
        
        return tokenizer.decode(generated)


# ==============================================================================
# PART 4: Preparing Training Data
# ==============================================================================

print("\n" + "=" * 70)
print("PART 4: Preparing Training Data")
print("=" * 70)

print("""
For language modeling, we create input-target pairs:
    
    Text:    "Hello World"
    Input:   "Hello Worl"  → predict next char for each position
    Target:  "ello World"  → the actual next characters
    
The model learns: given "H", predict "e"; given "He", predict "l"; etc.
""")


class TextDataset(Dataset):
    """
    Dataset for character-level language modeling.
    
    Creates sequences of fixed length from the text.
    """
    
    def __init__(self, text: str, tokenizer: CharTokenizer, seq_length: int = 32):
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        
        # Encode entire text
        self.tokens = tokenizer.encode(text)
        
        # Calculate how many sequences we can make
        self.num_sequences = len(self.tokens) - seq_length
        
        print(f"  Created dataset with {self.num_sequences} sequences")
        print(f"  Sequence length: {seq_length}")
    
    def __len__(self) -> int:
        return self.num_sequences
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Get sequence starting at idx
        sequence = self.tokens[idx:idx + self.seq_length + 1]
        
        # Input: all but last token
        # Target: all but first token (shifted by 1)
        input_seq = torch.tensor(sequence[:-1])
        target_seq = torch.tensor(sequence[1:])
        
        return input_seq, target_seq


# Create tokenizer and dataset
print("\n  Creating tokenizer and dataset...")
tokenizer = CharTokenizer(sample_text)
dataset = TextDataset(sample_text, tokenizer, seq_length=32)

# Create data loader (batches data for training)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

# Show a sample
sample_input, sample_target = dataset[0]
print(f"\n  Sample input-target pair:")
print(f"    Input:  '{tokenizer.decode(sample_input.tolist())}'")
print(f"    Target: '{tokenizer.decode(sample_target.tolist())}'")


# ==============================================================================
# PART 5: Training the Model
# ==============================================================================

print("\n" + "=" * 70)
print("PART 5: Training the Model")
print("=" * 70)

# Create model
model = TinyLanguageModel(
    vocab_size=tokenizer.vocab_size,
    embedding_dim=32,
    hidden_dim=64,
    num_layers=2,
)

# Loss function: Cross Entropy
# Measures how well predicted probabilities match actual next tokens
criterion = nn.CrossEntropyLoss()

# Optimizer: Adam (better than plain SGD for most tasks)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Training loop
print("\n  Training...")
num_epochs = 100

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    
    for batch_input, batch_target in dataloader:
        # Forward pass
        logits, _ = model(batch_input)
        
        # Reshape for loss function
        # logits: [batch, seq, vocab] → [batch*seq, vocab]
        # target: [batch, seq] → [batch*seq]
        loss = criterion(
            logits.view(-1, tokenizer.vocab_size),
            batch_target.view(-1)
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    # Print progress
    if (epoch + 1) % 20 == 0:
        avg_loss = total_loss / len(dataloader)
        print(f"    Epoch {epoch+1:3d} | Loss: {avg_loss:.4f}")


# ==============================================================================
# PART 6: Generating Text
# ==============================================================================

print("\n" + "=" * 70)
print("PART 6: Generating Text")
print("=" * 70)

print("\n  Generating text with different prompts and temperatures:\n")

# Generate from different prompts
prompts = ["ROMEO:", "JULIET:", "O "]

for prompt in prompts:
    print(f"  Prompt: '{prompt}'")
    
    # Lower temperature = more deterministic, higher = more random
    for temp in [0.5, 1.0]:
        generated = model.generate(
            tokenizer,
            prompt=prompt,
            max_length=80,
            temperature=temp
        )
        print(f"    temp={temp}: {generated[:100]}...")
    print()


# ==============================================================================
# PART 7: Examining What the Model Learned
# ==============================================================================

print("\n" + "=" * 70)
print("PART 7: Examining What the Model Learned")
print("=" * 70)

print("\n  Embedding vectors for some characters:")
print("  (Similar characters should have similar vectors)")

# Look at embeddings for some characters
chars_to_check = ['a', 'e', 'i', 'o', 'u', 'R', 'J', '.', ',', ' ']
for char in chars_to_check:
    if char in tokenizer.char_to_id:
        idx = tokenizer.char_to_id[char]
        vec = model.embedding.weight[idx].detach().numpy()
        vec_str = ', '.join([f'{v:.2f}' for v in vec[:6]])
        print(f"    '{char}' (id={idx:2d}): [{vec_str}, ...]")


print("\n" + "=" * 70)
print("KEY TAKEAWAYS")
print("=" * 70)
print("""
1. TOKENIZATION: Convert text → numbers
   - Character-level: each character = one token
   - Subword (GPT-style): common words stay whole, rare split

2. EMBEDDING: Convert token IDs → vectors
   - A lookup table (matrix) that's learned during training
   - Similar tokens get similar vectors

3. SEQUENCE MODEL (LSTM/Transformer): Process sequences
   - Takes in sequence of vectors
   - Outputs sequence of new vectors
   - Learns patterns in the sequence

4. LANGUAGE MODELING: Predict next token
   - Input: "Hello Worl"
   - Target: "ello World"
   - Learn probability distribution over vocabulary

5. GENERATION: Sample from learned distribution
   - Temperature controls randomness
   - Low temp = safe/repetitive, high temp = creative/chaotic
""")

print("\nNext: Run 04_transformer.py to see how modern LLMs work!")
