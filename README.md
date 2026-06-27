## Nano-LLM: **Character-Level Bigram Model**

This project is a foundational "Nano-LLM" built from scratch using PyTorch. It demonstrates the core mechanics behind
Large Language Models (like GPT) by training a neural network to predict the next character in a sequence. It learns the
statistical patterns of a provided text snippet and generates entirely new sentences based on those patterns.

### Features

- **Custom Tokenizer:** Includes a character-level encoder and decoder to translate raw human text into integer tensors
  that
  the neural network can process.


- **PyTorch Neural Network:** Implements a `BigramLanguageModel` using PyTorch's nn.Module and nn.Embedding to create a
  probability lookup table for character sequences.


- **Optimized Training Loop:** Features a batched training process using the `AdamW` optimizer and `CrossEntropyLoss` to
  evaluate
  and adjust the model's accuracy over time.


- **Text Generation (Inference):** Uses multinomial sampling across a probability distribution to generate entirely new,
  untrained text sequences based on a starting seed character.

## Prerequisites

This script requires Python 3.x and PyTorch. You can install PyTorch via pip:

```
pip install torch

```

## Usage

1. Save the provided Python code as `nano_llm.py`.

2. Run the script directly from your terminal:

```
python nano_llm.py

```

## What to Expect

When you run the script, the pipeline will execute in three phases:

1. **_Data Prep:_** It will parse the training text, calculate the unique vocabulary size, and build the
   string-to-integer
   mappings.


2. **_Training_**: The model will run through 1,000 training steps, printing the loss (error rate) every 200 steps. You
   should
   see this number decrease as the model learns.


3. **_Generation:_** Once trained, the model will output a newly generated string of 100 characters.

## Next Steps & Upgrades

This is a foundational Bigram model (it only looks at the immediately preceding character to make a guess). To upgrade
this into a modern architecture:

- Swap the **`nn.Embedding table`** for a **Transformer Block** (Multi-Head Self-Attention).

Increase the dataset from a few sentences to a large text file (like a complete book or code repository).