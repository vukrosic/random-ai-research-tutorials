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
