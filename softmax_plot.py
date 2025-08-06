
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

# Sample input vector (logits)
input_logits = torch.tensor([1.0, 2.0, 3.0, 2.0, 1.0])

# Apply Softmax function
softmax_output = F.softmax(input_logits, dim=0)

print("Input Logits:", input_logits.numpy())
print("Softmax Output:", softmax_output.numpy())
print("Sum of Softmax Output:", softmax_output.sum().item())

# Plotting the transformation
fig, ax = plt.subplots(figsize=(8, 5))

indices = np.arange(len(input_logits))
width = 0.35

ax.bar(indices - width/2, input_logits.numpy(), width, label='Input Logits', color='skyblue')
ax.bar(indices + width/2, softmax_output.numpy(), width, label='Softmax Probabilities', color='lightcoral')

ax.set_xlabel('Element Index')
ax.set_ylabel('Value')
ax.set_title('Softmax Transformation: Logits to Probabilities')
ax.set_xticks(indices)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('tutorial/softmax_transformation.png')
