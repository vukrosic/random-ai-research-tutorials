
# Understanding the Softmax Function

The Softmax function is a crucial component in many neural networks, especially in the output layer of classification models. Its primary role is to convert a vector of arbitrary real numbers into a probability distribution, where the probabilities of each value are between 0 and 1 and sum up to 1.

## What Softmax Does

Given a vector of real numbers (often called "logits" or "scores"), the Softmax function calculates the exponential of each value and then normalizes these exponentials by dividing by the sum of all exponentials. This ensures that the output values can be interpreted as probabilities.

The formula for Softmax for a given element `z_i` in a vector `z` is:

`softmax(z_i) = exp(z_i) / sum(exp(z_j) for all j)`

## The Code

Here is the Python code using PyTorch to demonstrate the Softmax function on a sample input vector. We will then plot the input values and their corresponding Softmax probabilities to visualize the transformation.

```python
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
```

## The Visualization

In the plot below, the blue bars represent the original input logits, and the red bars represent the output probabilities after applying the Softmax function. Notice how the Softmax function emphasizes larger input values by assigning them significantly higher probabilities, while smaller values get compressed towards zero. Also, observe that the sum of the red bars (probabilities) equals 1.

![Softmax Transformation](softmax_transformation.png)
