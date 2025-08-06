## 8. Recurrent Neural Networks (RNNs): Processing Sequences

Recurrent Neural Networks (RNNs) are designed to process sequential data, such as time series, natural language, or audio. Unlike traditional feedforward networks, RNNs have connections that allow information to flow in loops, enabling them to maintain an internal "memory" or hidden state that captures information from previous steps in the sequence.

### How RNNs Work

At each step in a sequence, an RNN takes an input and the hidden state from the previous step. It then combines these to produce an output and an updated hidden state. This hidden state is passed to the next step, allowing the network to learn dependencies across time.

### The Code

Here is a Python code snippet demonstrating a simple RNN in PyTorch. We'll create a basic RNN and pass a short sequence through it to observe how the hidden state changes.

```python
import torch
import torch.nn as nn

# Define a simple RNN
# input_size: dimension of input at each time step
# hidden_size: dimension of the hidden state
# batch_first=True: input/output tensors are (batch, seq, feature)
rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True)

# Create a dummy input sequence
# (batch_size, sequence_length, input_size)
input_sequence = torch.randn(1, 5, 10) # 1 sample, 5 time steps, 10 features per step

# Initialize hidden state (optional, defaults to zeros if not provided)
h0 = torch.randn(1, 1, 20) # (num_layers * num_directions, batch_size, hidden_size)

# Pass the sequence through the RNN
# output: (batch_size, sequence_length, hidden_size * num_directions)
# hn: (num_layers * num_directions, batch_size, hidden_size)
output, hn = rnn(input_sequence, h0)

print("Input Sequence Shape:", input_sequence.shape)
print("Initial Hidden State Shape:", h0.shape)
print("Output Sequence Shape:", output.shape)
print("Final Hidden State Shape:", hn.shape)

print("\nFirst time step output (from output sequence):\n", output[0, 0, :5]) # Show first 5 elements of first time step output
print("\nFinal hidden state (from hn):\n", hn[0, 0, :5]) # Show first 5 elements of final hidden state

# You can also manually iterate through the sequence to see hidden state changes
print("\n--- Manual RNN Step-by-Step ---")
h_t = h0
for t in range(input_sequence.size(1)): # Iterate through sequence length
    input_t = input_sequence[:, t, :].unsqueeze(1) # Get input for current time step
    output_t, h_t = rnn(input_t, h_t)
    print(f"Time Step {t+1}: Hidden State (first 5 elements): {h_t[0, 0, :5].detach().numpy()}")

```

### Explanation

In the code above, we define a simple RNN. When we pass an `input_sequence` through it, the RNN processes each element of the sequence one by one, updating its `hidden_state` at each step. The `output` tensor contains the output for each time step, and `hn` is the final hidden state after processing the entire sequence. The manual step-by-step demonstration shows how the hidden state evolves with each new input in the sequence.