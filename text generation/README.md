# Text Generation Using LSTM

A simple word-level text generation project built with TensorFlow and Keras. The model learns patterns from a small, built-in corpus about artificial intelligence and generates additional words from a user-provided seed phrase.

## How It Works

1. The built-in text is converted to lowercase and tokenized into words.
2. N-gram sequences are created from each line of the corpus.
3. The sequences are padded and split into input words and target words.
4. An LSTM neural network is trained to predict the next word.
5. The trained model generates text by sampling predictions using a temperature value.

## Requirements

- Python 3.9 or later
- TensorFlow
- NumPy

Install the dependencies with:

```bash
pip install tensorflow numpy
```

## Run the Project

```bash
python lstm_text_generation.py
```

The program trains the model and then opens an interactive prompt. Enter a seed phrase, specify how many words to generate, and use `quit` or `exit` to close the program.

Example:

```text
Enter Seed Phrase: artificial intelligence
How many words to generate? (default 10): 10
```

## Model Details

- Tokenization: Keras word tokenizer
- Embedding dimension: 30
- LSTM units: 100
- Dropout: 0.1
- Optimizer: Adam
- Loss function: Categorical cross-entropy
- Training: 50 epochs
- Generation temperature: 0.7 by default

A lower temperature produces more predictable text, while a higher temperature produces more varied text.

## Project Structure

```text
.
├── text generation/
│   └── lstm_text_generation.py
└── README.md
```

## Limitations

This project is intended for learning and demonstration. The training corpus is small and fixed within the Python script, so generated text may be repetitive or grammatically inconsistent. The model is retrained every time the script runs.
