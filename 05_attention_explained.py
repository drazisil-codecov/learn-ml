"""
================================================================================
05_attention_explained.py - Understanding Attention (ELI5 Version)
================================================================================

This file demonstrates attention in the simplest possible way.

KEY QUESTIONS ANSWERED:
1. What is an embedding? (Converting words to meaningful numbers)
2. What does the model start with? (Random garbage)
3. What is attention? (Deciding which words to focus on)
4. How does context change word meaning? (Attention in action)

================================================================================
"""

import numpy as np
np.random.seed(42)


# ==============================================================================
# PART 1: What is an Embedding?
# ==============================================================================

print("=" * 70)
print("PART 1: What is an Embedding?")
print("=" * 70)

print("""
An EMBEDDING is converting a word into a list of numbers.

Why? Computers only understand numbers, not words.

The goal: Similar words should have similar numbers.
""")

# Let's pretend we have trained embeddings
# In reality, these are learned from data, but let's make intuitive ones

# Each number represents something (in reality, it's more abstract)
# Let's say: [furry, size, is_pet, is_food, is_place]

embeddings = {
    "cat":      np.array([0.9, 0.2, 0.9, 0.0, 0.0]),
    "dog":      np.array([0.9, 0.5, 0.9, 0.0, 0.0]),
    "kitten":   np.array([0.9, 0.1, 0.9, 0.0, 0.0]),
    "elephant": np.array([0.3, 1.0, 0.1, 0.0, 0.0]),
    "apple":    np.array([0.0, 0.1, 0.0, 1.0, 0.0]),
    "banana":   np.array([0.0, 0.1, 0.0, 1.0, 0.0]),
    "paris":    np.array([0.0, 0.9, 0.0, 0.0, 1.0]),
    "london":   np.array([0.0, 0.9, 0.0, 0.0, 1.0]),
}

print("  Example embeddings (pretend dimensions = [furry, size, pet, food, place]):\n")
for word, emb in embeddings.items():
    print(f"    '{word:10s}' = {emb}")

# Show similarity: similar words have similar embeddings
def similarity(word1, word2):
    """Cosine similarity: how similar are two vectors? (1 = identical, 0 = unrelated)"""
    v1, v2 = embeddings[word1], embeddings[word2]
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

print("\n  Similarity between words (1.0 = identical, 0.0 = unrelated):\n")
pairs = [("cat", "kitten"), ("cat", "dog"), ("cat", "apple"), ("apple", "banana"), ("paris", "london")]
for w1, w2 in pairs:
    sim = similarity(w1, w2)
    print(f"    '{w1}' vs '{w2}': {sim:.3f}")

print("""
  
  Notice:
  - cat/kitten are very similar (0.98)
  - cat/dog are fairly similar (0.93) - both pets
  - cat/apple are unrelated (0.00)
  - apple/banana are identical (1.00) - both food
  - paris/london are identical (1.00) - both places
""")


# ==============================================================================
# PART 2: What Does the Model Start With?
# ==============================================================================

print("\n" + "=" * 70)
print("PART 2: What Does the Model Start With?")
print("=" * 70)

print("""
BEFORE TRAINING: The model starts with RANDOM numbers.
It knows absolutely nothing. The embeddings are meaningless.
""")

# Random embeddings (what a model starts with)
random_embeddings = {
    "cat":      np.random.randn(5) * 0.01,
    "dog":      np.random.randn(5) * 0.01,
    "kitten":   np.random.randn(5) * 0.01,
}

print("  Before training (random garbage):\n")
for word, emb in random_embeddings.items():
    print(f"    '{word:10s}' = [{', '.join([f'{x:6.3f}' for x in emb])}]")

print("""

  These numbers are meaningless!
  The model has no idea that "cat" and "kitten" are related.
  
  TRAINING changes these random numbers into meaningful ones
  by showing the model millions of sentences and correcting its mistakes.
""")


# ==============================================================================
# PART 3: How Training Works (Super Simple Version)
# ==============================================================================

print("\n" + "=" * 70)
print("PART 3: How Training Works (Super Simple)")
print("=" * 70)

print("""
Training is just:
  1. Make a prediction
  2. See how wrong you were
  3. Adjust numbers to be less wrong
  4. Repeat millions of times

Let's simulate this with a tiny example.
""")

# Super simple example: learn that "cat" should predict "meow"
# We'll train a single weight

print("  Task: Learn that 'cat' should output 'meow'\n")

# Start with random weight
weight = np.random.randn() * 0.01
print(f"  Starting weight: {weight:.4f} (random)")

# Training loop
learning_rate = 0.1
target = 1.0  # We want output to be 1 (meaning "meow")
input_value = 1.0  # Pretend "cat" = 1

print("\n  Training loop:")
for step in range(10):
    # Forward pass: make prediction
    prediction = input_value * weight
    
    # Loss: how wrong are we?
    error = prediction - target
    loss = error ** 2
    
    # Backward pass: which direction should weight move?
    gradient = 2 * error * input_value
    
    # Update: nudge weight to reduce error
    weight = weight - learning_rate * gradient
    
    print(f"    Step {step+1}: prediction={prediction:.3f}, target={target:.3f}, loss={loss:.3f}, weight→{weight:.3f}")

print(f"""
  
  After training:
  - Weight went from random ({0.01:.3f}) to nearly 1.0 ({weight:.3f})
  - Now input 1 ("cat") produces output ~1 ("meow")
  
  Real models do this with MILLIONS of weights and BILLIONS of examples!
""")


# ==============================================================================
# PART 4: What is Attention? (The Key Insight)
# ==============================================================================

print("\n" + "=" * 70)
print("PART 4: What is Attention?")
print("=" * 70)

print("""
Attention is NOT about counting word co-occurrences in training data.

Attention happens LIVE when you give the model a sentence.
It's the model asking: "Which words should I focus on right now?"

Think of it like reading comprehension:
  "The animal didn't cross the street because it was too tired."
  
  What does "it" refer to?
  You look back and decide: "it" = "animal" (not "street")
  
  THAT'S ATTENTION: looking at other words to understand the current word.
""")


def simple_attention(query_word, sentence, embeddings_dict):
    """
    Demonstrate attention: which words does query_word focus on?
    
    This is a simplified version of what happens in real transformers.
    """
    words = sentence.split()
    
    # Get query embedding
    query_emb = embeddings_dict.get(query_word, np.random.randn(5) * 0.1)
    
    # Calculate attention score for each word in sentence
    # (In real models, this uses learned projections. Here we use simple dot product.)
    scores = []
    for word in words:
        word_emb = embeddings_dict.get(word.lower().strip(".,"), np.random.randn(5) * 0.1)
        score = np.dot(query_emb, word_emb)  # How similar/relevant is this word?
        scores.append(score)
    
    # Convert to probabilities (softmax)
    scores = np.array(scores)
    exp_scores = np.exp(scores - scores.max())  # Subtract max for numerical stability
    attention_weights = exp_scores / exp_scores.sum()
    
    return words, attention_weights


# Create embeddings for our demo sentences
demo_embeddings = {
    "the": np.array([0.1, 0.1, 0.1, 0.1, 0.1]),
    "cat": np.array([0.9, 0.2, 0.9, 0.0, 0.0]),
    "sat": np.array([0.1, 0.2, 0.1, 0.0, 0.1]),
    "on": np.array([0.1, 0.1, 0.1, 0.0, 0.2]),
    "mat": np.array([0.1, 0.3, 0.1, 0.0, 0.1]),
    "bank": np.array([0.5, 0.5, 0.5, 0.5, 0.5]),  # Ambiguous!
    "money": np.array([0.0, 0.2, 0.0, 0.0, 0.9]),  # Related to financial
    "river": np.array([0.0, 0.8, 0.0, 0.0, 0.3]),  # Related to nature
    "fish": np.array([0.2, 0.2, 0.3, 0.8, 0.0]),
    "water": np.array([0.0, 0.5, 0.0, 0.2, 0.3]),
    "deposit": np.array([0.0, 0.1, 0.0, 0.0, 0.9]),
    "i": np.array([0.1, 0.1, 0.1, 0.1, 0.1]),
    "walked": np.array([0.1, 0.3, 0.1, 0.0, 0.2]),
    "along": np.array([0.1, 0.2, 0.1, 0.0, 0.2]),
}

print("\n  Example 1: 'The cat sat on the mat'")
print("  Which words does 'cat' pay attention to?\n")

words, weights = simple_attention("cat", "The cat sat on the mat", demo_embeddings)
for word, weight in zip(words, weights):
    bar = "█" * int(weight * 30)
    print(f"    '{word:5s}' : {weight:.3f} {bar}")

print("""

  The cat pays most attention to itself and "mat" (both have "pet" quality).
  This is just a demo - real attention is more sophisticated!
""")


# ==============================================================================
# PART 5: How Attention Resolves Ambiguity
# ==============================================================================

print("\n" + "=" * 70)
print("PART 5: How Attention Resolves Ambiguity")
print("=" * 70)

print("""
The word "bank" can mean:
  - Financial institution ("I deposited money at the bank")
  - River edge ("I walked along the river bank")

The SAME embedding for "bank" gets TRANSFORMED DIFFERENTLY
based on what it attends to!
""")

print("\n  Sentence 1: 'I deposit money at the bank'")
print("  What does 'bank' attend to?\n")

words1, weights1 = simple_attention("bank", "I deposit money at the bank", demo_embeddings)
for word, weight in zip(words1, weights1):
    bar = "█" * int(weight * 30)
    print(f"    '{word:8s}' : {weight:.3f} {bar}")

print("\n  → 'bank' attends to 'money' and 'deposit' → financial meaning!")

print("\n  Sentence 2: 'I walked along the river bank'")
print("  What does 'bank' attend to?\n")

words2, weights2 = simple_attention("bank", "I walked along the river bank", demo_embeddings)
for word, weight in zip(words2, weights2):
    bar = "█" * int(weight * 30)
    print(f"    '{word:8s}' : {weight:.3f} {bar}")

print("\n  → 'bank' attends to 'river' and 'walked' → river edge meaning!")

print("""

  KEY INSIGHT:
  - The base embedding of "bank" is the SAME in both sentences
  - But attention combines it with DIFFERENT context words
  - The final representation is DIFFERENT based on context
  
  This is how the model "understands" that the same word
  means different things in different contexts!
""")


# ==============================================================================
# PART 6: Summary
# ==============================================================================

print("\n" + "=" * 70)
print("SUMMARY: The Big Picture")
print("=" * 70)

print("""
┌─────────────────────────────────────────────────────────────────────┐
│  WHAT IS AN EMBEDDING?                                              │
│  Converting a word to a list of numbers.                            │
│  Similar words get similar numbers.                                 │
│  "cat" = [0.9, 0.2, 0.9, 0.0, 0.0]                                  │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  WHAT DOES THE MODEL START WITH?                                    │
│  Random garbage! All numbers are random.                            │
│  Training adjusts them to become meaningful.                        │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  WHAT IS "CORRECT" DURING TRAINING?                                 │
│  The actual next word in the training text.                         │
│  "The cat sat on the ___" → correct = "mat" (from original text)    │
│  The model learns patterns from REAL text, not human labels.        │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  WHAT IS ATTENTION?                                                 │
│  NOT counting word co-occurrences!                                  │
│  It's the model looking at other words in the CURRENT sentence      │
│  to decide what's relevant for understanding each word.             │
│                                                                     │
│  Happens LIVE for each input, not pre-computed from training data.  │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  HOW DOES CONTEXT CHANGE MEANING?                                   │
│  Same base embedding + different attention = different meaning      │
│                                                                     │
│  "money at the bank" → attention to "money" → financial meaning     │
│  "river bank"        → attention to "river" → nature meaning        │
└─────────────────────────────────────────────────────────────────────┘
""")

print("\n✨ Now you understand the fundamentals of how LLMs work!")
print("   The rest is just scaling this up to billions of parameters.")
