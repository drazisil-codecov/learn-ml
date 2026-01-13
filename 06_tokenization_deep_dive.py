"""
================================================================================
06_tokenization_deep_dive.py - How Words Become Numbers
================================================================================

This file explains:
1. How vocabulary is built
2. How words get assigned numbers
3. What happens with unknown words
4. How subword tokenization works

================================================================================
"""


# ==============================================================================
# PART 1: Simple Word-Level Tokenization (Old Approach)
# ==============================================================================

print("=" * 70)
print("PART 1: Simple Word-Level Tokenization")
print("=" * 70)

print("""
The simplest approach: each unique word gets a number.

Step 1: Scan training text
Step 2: Build vocabulary (unique words → IDs)
Step 3: Create embedding matrix with random values
""")


class SimpleTokenizer:
    """
    Word-level tokenizer (old approach, has limitations).
    """
    
    def __init__(self):
        self.word_to_id = {"<PAD>": 0, "<UNK>": 1}  # Special tokens
        self.id_to_word = {0: "<PAD>", 1: "<UNK>"}
        self.next_id = 2
    
    def build_vocab(self, text: str):
        """Build vocabulary from training text."""
        words = text.lower().split()
        for word in words:
            # Remove punctuation for simplicity
            word = word.strip(".,!?\"'")
            if word and word not in self.word_to_id:
                self.word_to_id[word] = self.next_id
                self.id_to_word[self.next_id] = word
                self.next_id += 1
        
        print(f"  Built vocabulary with {len(self.word_to_id)} words")
    
    def encode(self, text: str) -> list[int]:
        """Convert text to token IDs."""
        words = text.lower().split()
        ids = []
        for word in words:
            word = word.strip(".,!?\"'")
            if word in self.word_to_id:
                ids.append(self.word_to_id[word])
            else:
                ids.append(self.word_to_id["<UNK>"])  # Unknown word!
        return ids
    
    def decode(self, ids: list[int]) -> str:
        """Convert token IDs back to text."""
        return " ".join(self.id_to_word.get(i, "<UNK>") for i in ids)


# Demo
training_text = """
The cat sat on the mat. The dog ran in the park.
I love my cat. My dog is friendly.
"""

print("\n  Training text sample:")
print(f"  '{training_text[:50]}...'")

tokenizer = SimpleTokenizer()
tokenizer.build_vocab(training_text)

print("\n  Vocabulary (first 15 words):")
for word, idx in list(tokenizer.word_to_id.items())[:15]:
    print(f"    '{word}' → {idx}")

# Test encoding
test_sentence = "The cat sat on the rug"
encoded = tokenizer.encode(test_sentence)
print(f"\n  Encoding: '{test_sentence}'")
print(f"  → {encoded}")
print(f"  Note: 'rug' became 1 (<UNK>) because it wasn't in training!")


# ==============================================================================
# PART 2: The Problem with Word-Level Tokenization
# ==============================================================================

print("\n" + "=" * 70)
print("PART 2: The Problem with Unknown Words")
print("=" * 70)

print("""
Problem: Any word not in training data becomes <UNK>!

This loses all information about the word.
""")

test_cases = [
    "The cat sat on the mat",      # All known
    "The cat sat on the rug",      # "rug" unknown
    "Quantum physics is amazing",   # Most unknown
    "TensorFlow uses embeddings",   # All unknown
]

print("\n  Encoding test sentences:\n")
for sentence in test_cases:
    encoded = tokenizer.encode(sentence)
    decoded = tokenizer.decode(encoded)
    unk_count = encoded.count(1)
    print(f"  '{sentence}'")
    print(f"  → IDs: {encoded}")
    print(f"  → Decoded: '{decoded}'")
    print(f"  → Unknown words: {unk_count}")
    print()


# ==============================================================================
# PART 3: Subword Tokenization (Modern Approach)
# ==============================================================================

print("=" * 70)
print("PART 3: Subword Tokenization (How Modern LLMs Work)")
print("=" * 70)

print("""
Solution: Don't tokenize whole words - tokenize SUBWORD PIECES!

Common algorithms:
- BPE (Byte Pair Encoding) - used by GPT-2, GPT-3
- WordPiece - used by BERT
- SentencePiece - used by LLaMA, T5

The idea:
1. Start with individual characters
2. Repeatedly merge the most common pairs
3. Build up common subwords

Result: "embedding" → ["embed", "##ding"]
        "unbelievable" → ["un", "believ", "##able"]
""")


class SimpleBPE:
    """
    Simplified Byte Pair Encoding tokenizer.
    
    This is a teaching implementation - real BPE is more sophisticated.
    """
    
    def __init__(self):
        # Start with character-level vocabulary
        self.vocab = {}
        self.merges = []  # List of merge rules learned
    
    def train(self, text: str, num_merges: int = 20):
        """Learn merge rules from text."""
        # Split text into characters with word boundaries
        words = text.lower().split()
        
        # Count character sequences
        # Format: ("c", "a", "t") for "cat"
        word_freqs = {}
        for word in words:
            word = word.strip(".,!?\"'")
            if word:
                chars = tuple(word) + ("</w>",)  # </w> = end of word
                word_freqs[chars] = word_freqs.get(chars, 0) + 1
        
        print(f"  Starting with {len(set(''.join(words)))} unique characters")
        
        # Repeatedly merge most common pair
        for i in range(num_merges):
            # Count pairs
            pairs = {}
            for word, freq in word_freqs.items():
                for j in range(len(word) - 1):
                    pair = (word[j], word[j + 1])
                    pairs[pair] = pairs.get(pair, 0) + freq
            
            if not pairs:
                break
            
            # Find most common pair
            best_pair = max(pairs, key=pairs.get)
            self.merges.append(best_pair)
            
            # Merge this pair in all words
            new_word_freqs = {}
            for word, freq in word_freqs.items():
                new_word = []
                j = 0
                while j < len(word):
                    if j < len(word) - 1 and (word[j], word[j + 1]) == best_pair:
                        new_word.append(word[j] + word[j + 1])
                        j += 2
                    else:
                        new_word.append(word[j])
                        j += 1
                new_word_freqs[tuple(new_word)] = freq
            
            word_freqs = new_word_freqs
            
            if i < 10:  # Print first 10 merges
                print(f"    Merge {i+1}: '{best_pair[0]}' + '{best_pair[1]}' → '{best_pair[0] + best_pair[1]}'")
        
        # Build final vocabulary
        self.vocab = {"<PAD>": 0, "<UNK>": 1}
        idx = 2
        for word in word_freqs:
            for token in word:
                if token not in self.vocab:
                    self.vocab[token] = idx
                    idx += 1
        
        print(f"\n  Final vocabulary size: {len(self.vocab)} tokens")
    
    def tokenize(self, text: str) -> list[str]:
        """Tokenize text using learned merge rules."""
        words = text.lower().split()
        tokens = []
        
        for word in words:
            word = word.strip(".,!?\"'")
            if not word:
                continue
            
            # Start with characters
            chars = list(word) + ["</w>"]
            
            # Apply merge rules in order
            for merge in self.merges:
                i = 0
                while i < len(chars) - 1:
                    if (chars[i], chars[i + 1]) == merge:
                        chars = chars[:i] + [chars[i] + chars[i + 1]] + chars[i + 2:]
                    else:
                        i += 1
            
            tokens.extend(chars)
        
        return tokens


# Train BPE on sample text
training_text = """
The cat sat on the mat. The dog ran in the park.
I love my cat. My dog is friendly. Cats and dogs are pets.
The cats sat on the mats. Dogs run in parks.
Sitting cats watch running dogs carefully.
"""

print("\n  Training BPE tokenizer:")
bpe = SimpleBPE()
bpe.train(training_text, num_merges=30)

# Test on various inputs
print("\n  Tokenizing test sentences:\n")
test_sentences = [
    "cat",
    "cats",
    "catdog",           # New compound!
    "sitting",
    "unbelievable",     # Never seen before
]

for sentence in test_sentences:
    tokens = bpe.tokenize(sentence)
    print(f"  '{sentence}' → {tokens}")


# ==============================================================================
# PART 4: How Real Tokenizers Handle Everything
# ==============================================================================

print("\n" + "=" * 70)
print("PART 4: How Real Tokenizers Handle Any Input")
print("=" * 70)

print("""
Modern tokenizers (GPT, Claude, LLaMA) can handle ANYTHING:

1. Common words → single token
   "the" → [464]

2. Less common words → multiple tokens  
   "embedding" → [embed, ding]

3. Rare words → broken into characters
   "xyzzy" → [x, y, z, z, y]

4. Numbers → digit groups
   "12345" → [123, 45]

5. Code → symbols preserved
   "print()" → [print, (, )]

6. Emojis → special tokens or byte fallback
   "😀" → [<emoji_smile>]

7. Any language → works!
   "こんにちは" → [こん, にち, は]

The key: There are NO unknown tokens! Everything breaks down eventually.
""")


# ==============================================================================
# PART 5: From Tokens to Embeddings
# ==============================================================================

print("=" * 70)
print("PART 5: From Tokens to Embeddings")
print("=" * 70)

print("""
Once you have token IDs, you look up their embeddings:

Token IDs:     [42, 156, 892]
                 │     │    │
                 ▼     ▼    ▼
Embedding    ┌─────────────────────┐
Matrix       │ Row 42:  [0.1, ...] │ → looked up
(PARAMETERS) │ Row 156: [0.5, ...] │ → looked up  
             │ Row 892: [0.3, ...] │ → looked up
             └─────────────────────┘

The embedding matrix is:
- Created once when model is initialized (random values)
- Has shape [vocab_size, embedding_dim]
- LEARNED during training (values change to become meaningful)
- Saved when you save the model
""")

import numpy as np
np.random.seed(42)

# Simulate embedding lookup
vocab_size = 1000
embedding_dim = 8

# Create random embedding matrix (this is what untrained model has)
embedding_matrix = np.random.randn(vocab_size, embedding_dim) * 0.01

print(f"\n  Embedding matrix shape: [{vocab_size}, {embedding_dim}]")
print(f"  Total parameters: {vocab_size * embedding_dim:,}")

# Look up embeddings for some tokens
token_ids = [42, 156, 892]
print(f"\n  Looking up embeddings for token IDs {token_ids}:")
for tid in token_ids:
    emb = embedding_matrix[tid]
    emb_str = ", ".join([f"{x:.3f}" for x in emb])
    print(f"    Token {tid}: [{emb_str}]")


# ==============================================================================
# PART 6: Summary
# ==============================================================================

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

print("""
┌─────────────────────────────────────────────────────────────────────┐
│  HOW DOES EACH WORD GET A NUMBER?                                   │
│                                                                     │
│  1. Build vocabulary from training data                             │
│  2. Assign each unique token an ID (0, 1, 2, ...)                   │
│  3. Create embedding matrix: [vocab_size × embedding_dim]           │
│  4. Initialize with random values                                   │
│  5. Train to learn meaningful values                                │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  WHAT ABOUT UNKNOWN WORDS?                                          │
│                                                                     │
│  Old approach: Replace with <UNK> token (loses information!)        │
│  Modern approach: Subword tokenization (break into known pieces)    │
│                                                                     │
│  "quantum" → ["quant", "##um"]   (2 known tokens)                  │
│  "asdfgh"  → ["a", "s", "d", "f", "g", "h"]   (character fallback) │
│                                                                     │
│  Result: NO unknown tokens! Everything can be represented.          │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  ARE EMBEDDINGS ALWAYS SINGLE WORDS?                                │
│                                                                     │
│  NO! Tokens can be:                                                 │
│  - Whole words: "the" → 1 token                                     │
│  - Subwords: "running" → ["run", "##ning"] (2 tokens)              │
│  - Characters: "xyz" → ["x", "y", "z"] (3 tokens)                  │
│  - Punctuation: "!" → 1 token                                       │
│  - Spaces: " " is often included with following word               │
│                                                                     │
│  Common phrases rarely become single tokens.                        │
│  Usually they're multiple tokens that attention connects.           │
└─────────────────────────────────────────────────────────────────────┘

The key insight:
  TOKENS are arbitrary chunks of text (subwords, characters, etc.)
  EMBEDDINGS are the learned vector representations of those tokens
  The model learns which tokens mean similar things during training
""")
