# !pip install tensorflow numpy

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# --- 1. Dataset ---
# An enriched multi-line string dataset to provide more vocabulary and context
text_data = """
Artificial intelligence is the simulation of human intelligence processes by machines.
These processes include learning, reasoning, and self-correction.
Modern AI systems rely heavily on machine learning, where algorithms are trained on vast amounts of data to recognize patterns.
Deep learning, a subset of machine learning, uses artificial neural networks with multiple layers to solve complex problems.
Natural language processing, computer vision, and robotics are major fields of AI research.
As technology advances, AI continues to evolve, transforming industries and reshaping the future of human society.
Machine learning models can analyze historical data to predict future trends with remarkable accuracy.
Neural networks are inspired by the biological structure of the human brain, consisting of interconnected nodes or neurons.
Training a deep learning model requires significant computational power, often utilizing specialized hardware like GPUs or TPUs.
Generative AI refers to algorithms that can create new content, such as text, images, or music, based on learned patterns.
Ethics in AI is a growing concern, as developers strive to ensure algorithms are fair, transparent, and unbiased.
Autonomous vehicles use a combination of sensors, cameras, and AI to navigate roads safely without human intervention.
AI-powered chatbots and virtual assistants have revolutionized customer service by providing instant and personalized support.
The integration of AI in healthcare holds the promise of earlier disease detection and more effective treatment plans.
Data scientists play a crucial role in developing AI applications, as they clean, process, and analyze the data used for training.
Despite its rapid progress, AI still faces challenges such as understanding context and demonstrating true common sense.
Reinforcement learning is a type of machine learning where an agent learns to make decisions by performing actions and receiving rewards.
The future of work will likely involve a collaboration between humans and AI, with machines augmenting human capabilities.
Quantum computing has the potential to accelerate AI research by performing complex calculations at unprecedented speeds.
To build a successful AI system, one must carefully select the right algorithm, tune hyperparameters, and validate performance.
"""

# --- 2. Text Preprocessing ---
tokenizer = Tokenizer()
# Convert to lowercase and split by line
corpus = text_data.lower().split("\n")
# Remove empty strings if any
corpus = [line.strip() for line in corpus if line.strip() != ""]

# Tokenize words
tokenizer.fit_on_texts(corpus)
total_words = len(tokenizer.word_index) + 1

# Create input sequences
input_sequences = []
for line in corpus:
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)

# Pad sequences
max_sequence_len = max([len(x) for x in input_sequences])
input_sequences = np.array(pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre'))

# Create predictors (X) and labels (y)
X, labels = input_sequences[:,:-1], input_sequences[:,-1]
# Convert outputs to categorical format (one-hot encoding)
y = tf.keras.utils.to_categorical(labels, num_classes=total_words)

# --- 3. Build the LSTM Neural Network ---
model = Sequential()
# Embedding Layer
model.add(Embedding(input_dim=total_words, output_dim=30, input_length=max_sequence_len-1))
# LSTM Layer
model.add(LSTM(100, return_sequences=False))
model.add(Dropout(0.1))
# Dense Output Layer with softmax
model.add(Dense(total_words, activation='softmax'))

# Compile model
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print("\n--- Model Architecture ---")
model.summary()

# --- 4. Train the Model ---
print("\n--- Starting Model Training ---")
# Training for slightly more epochs since we have more data, to capture structure better
model.fit(X, y, epochs=50, verbose=1)

# --- 5. Generate Text Function with Temperature ---
def generate_text(seed_text, next_words, temperature=1.0):
    """
    Generates text using the trained LSTM model.
    temperature parameter controls randomness:
      - T < 1.0 makes it less random (more strict to patterns)
      - T = 1.0 is standard
      - T > 1.0 makes it more random (diverges more)
    """
    current_seed = seed_text
    
    for _ in range(next_words):
        # Convert seed_text to sequence
        token_list = tokenizer.texts_to_sequences([current_seed])[0]
        # Skip if seed text words are not in vocabulary
        if not token_list:
            break
            
        # Pad sequence
        token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
        
        # Predict probability for all words
        predicted_probs = model.predict(token_list, verbose=0)[0]
        
        # Apply temperature scaling to logits/probabilities to avoid repetitive loops
        predicted_probs = np.asarray(predicted_probs).astype('float64')
        predicted_probs = np.log(predicted_probs + 1e-7) / temperature 
        exp_preds = np.exp(predicted_probs)
        predicted_probs = exp_preds / np.sum(exp_preds) # re-normalize
        
        # Sample an index based on the probabilities
        probas = np.random.multinomial(1, predicted_probs, 1)
        predicted_index = np.argmax(probas)
        
        # Find word from index
        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted_index:
                output_word = word
                break
        current_seed += " " + output_word
        
    return current_seed

# --- 6. Interactive Testing ---
if __name__ == "__main__":
    print("\n=" * 50)
    print("LSTM Text Generation Model is Ready!")
    print("=" * 50)
    print("Type your seed text below to generate the next words.")
    print("Type 'quit' or 'exit' to stop the program.\n")
    
    while True:
        try:
            # Get seed phrase from user
            user_input = input("Enter Seed Phrase: ").strip()
            
            if user_input.lower() in ['quit', 'exit']:
                print("Exiting project. Have a great day!")
                break
            
            if not user_input:
                continue
                
            # Get number of words to generate
            num_words_input = input("How many words to generate? (default 10): ").strip()
            num_words = int(num_words_input) if num_words_input.isdigit() else 10
            
            print("\nGenerating text...")
            # Using a slightly lower temperature to keep it coherent 
            generated_sentence = generate_text(user_input, num_words, temperature=0.7)
            
            print("\n" + "-"*40)
            print("Result:", generated_sentence)
            print("-" * 40 + "\n")
            
        except KeyboardInterrupt:
            print("\nProject interrupted by user. Exiting...")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
