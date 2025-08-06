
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
