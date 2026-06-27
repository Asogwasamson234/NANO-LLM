import torch
import torch.nn as nn
from torch.nn import functional as F

# ==========================================
# 1. The Dataset & Tokenizer
# ==========================================
# A tiny dataset for our model to learn from.
# In a real LLM, this would be gigabytes of Wikipedia or web scrape data.
text = """
artificial intelligence is fascinating. 
building a language model from scratch helps you understand how neural networks predict text.
it is all about finding patterns in the data!
"""

# Extract all unique characters to build our "Vocabulary"
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Vocabulary Size: {vocab_size} unique characters")

# Create a mapping from characters to integers (and vice versa)
# Computers can't read text, so we tokenize characters into numbers.
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]  # string to integer list
decode = lambda l: ''.join([itos[i] for i in l])  # integer list to string

# Convert the entire text into a PyTorch Tensor
data = torch.tensor(encode(text), dtype=torch.long)


# ==========================================
# 2. The Neural Network Architecture
# ==========================================
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # Each token directly reads off the probabilities for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are both (Batch, Time) tensors of integers
        logits = self.token_embedding_table(idx)  # (Batch, Time, Channel)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            # CrossEntropyLoss measures how far off our predictions are from the actual next character
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # get the predictions
            logits, loss = self(idx)
            # focus only on the last time step
            logits = logits[:, -1, :]  # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)  # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


# ==========================================
# 3. Training Preparation
# ==========================================
model = BigramLanguageModel(vocab_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

batch_size = 4  # How many independent sequences will we process in parallel?
block_size = 8  # What is the maximum context length for predictions?


def get_batch():
    # Generate a small batch of data of inputs (x) and targets (y)
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


# ==========================================
# 4. The Training Loop
# ==========================================
print("\nTraining the model...")
for steps in range(1000):
    # Sample a batch of data
    xb, yb = get_batch()

    # Evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if steps % 200 == 0:
        print(f"Step {steps} | Loss: {loss.item():.4f}")

# ==========================================
# 5. Text Generation (Inference)
# ==========================================
print("\n--- Generating Text ---")
# Kick off generation with a single "space" character as the starting seed
context = torch.zeros((1, 1), dtype=torch.long)
generated_tokens = model.generate(context, max_new_tokens=100)[0].tolist()
print(decode(generated_tokens))
