
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

# --- Parameters ---
d_model = 16 # Dimension of embeddings and QKV vectors
sequence_length = 3 # Number of words in our sentence

# --- Create Dummy Data ---
sentence = ["The", "cat", "sat"]

# Create embeddings for each word
embeddings = torch.randn(sequence_length, d_model)

# --- QKV Transformation ---
# In a real model, these would be learned weight matrices
query_linear = nn.Linear(d_model, d_model, bias=False)
key_linear = nn.Linear(d_model, d_model, bias=False)
value_linear = nn.Linear(d_model, d_model, bias=False)

queries = query_linear(embeddings)
keys = key_linear(embeddings)
values = value_linear(embeddings)

# --- Calculate Attention Scores ---
# This is the core of the attention mechanism
# (Query * Key^T) / sqrt(d_k)
raw_scores = torch.matmul(queries, keys.transpose(-2, -1)) / np.sqrt(d_model)

# Apply softmax to get attention weights
attention_weights = F.softmax(raw_scores, dim=-1)

# --- Visualization ---
fig, ax = plt.subplots(figsize=(6, 6))
heatmap = ax.imshow(attention_weights.detach().numpy(), cmap='viridis')

ax.set_xticks(np.arange(len(sentence)))
ax.set_yticks(np.arange(len(sentence)))

ax.set_xticklabels(sentence)
ax.set_yticklabels(sentence)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# Loop over data dimensions and create text annotations.
for i in range(len(sentence)):
    for j in range(len(sentence)):
        text = ax.text(j, i, f"{attention_weights[i, j]:.2f}",
                       ha="center", va="center", color="w")

ax.set_title("Attention Scores Heatmap")
ax.set_xlabel("Key (Attended To)")
ax.set_ylabel("Query (Paying Attention)")
fig.tight_layout()

plt.savefig('tutorial/attention_scores.png')
plt.close(fig)

print("Generated tutorial/attention_scores.png")
