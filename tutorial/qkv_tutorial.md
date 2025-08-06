
# Understanding Query, Key, and Value (QKV) in LLMs

In Large Language Models (LLMs), especially within the context of attention mechanisms (like those in Transformers), the concepts of Query, Key, and Value (QKV) are fundamental. They allow the model to weigh the importance of different parts of the input sequence when processing each element.

## The Analogy: Searching for Information

Think of QKV like searching for information:

*   **Query (Q):** This is what you are looking for. (e.g., "What is the capital of France?")
*   **Key (K):** This describes what information is available. (e.g., a database entry: "Country: France, Capital: Paris")
*   **Value (V):** This is the actual information associated with the key. (e.g., "Paris")

In an LLM, for each word (or token) in a sentence, the model generates a Query, a Key, and a Value vector. When the model processes a specific word (its Query), it compares this Query to the Keys of all other words in the sentence. Words with Keys that are similar to the Query get more "attention," and their corresponding Values are weighted more heavily to form the output for that word.

## The Code: Simple QKV Transformation

In practice, Query, Key, and Value vectors are typically derived from the input embedding of a token through linear transformations (matrix multiplications). Here's a simplified Python example using PyTorch to show how an input vector can be transformed into Q, K, and V vectors.

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# Define the dimension of our input and QKV vectors
d_model = 4 # Example dimension

# Create a dummy input vector (e.g., an embedding for a word)
# In a real LLM, this would be a batch of embeddings
input_vector = torch.randn(d_model) 

# Define linear layers to transform input into Q, K, V
# In a real Transformer, these would be separate layers for each head
query_linear = nn.Linear(d_model, d_model, bias=False)
key_linear = nn.Linear(d_model, d_model, bias=False)
value_linear = nn.Linear(d_model, d_model, bias=False)

# Apply the transformations
query_vector = query_linear(input_vector)
key_vector = key_linear(input_vector)
value_vector = value_linear(input_vector)

print("Input Vector:", input_vector.detach().numpy())
print("Query Vector:", query_vector.detach().numpy())
print("Key Vector:", key_vector.detach().numpy())
print("Value Vector:", value_vector.detach().numpy())

# Plotting the vectors
fig, axs = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
fig.suptitle('Input and QKV Vectors', fontsize=16)

vectors = {
    'Input': input_vector.detach().numpy(),
    'Query': query_vector.detach().numpy(),
    'Key': key_vector.detach().numpy(),
    'Value': value_vector.detach().numpy()
}

colors = {
    'Input': 'gray',
    'Query': 'skyblue',
    'Key': 'lightcoral',
    'Value': 'lightgreen'
}

for i, (name, vec) in enumerate(vectors.items()):
    axs[i].bar(np.arange(d_model), vec, color=colors[name])
    axs[i].set_title(name)
    axs[i].set_ylabel('Value')
    axs[i].grid(axis='y', linestyle='--', alpha=0.7)

axs[-1].set_xlabel('Dimension')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('tutorial/qkv_vectors.png')
```

## The Visualization

Below, you can see the original input vector and the three transformed vectors: Query, Key, and Value. Each bar represents a dimension of the vector. While they all originate from the same input, their distinct transformations allow them to serve different roles in the attention mechanism.

![QKV Vectors](qkv_vectors.png)
