
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

class ComplexNet(nn.Module):
    def __init__(self):
        super(ComplexNet, self).__init__()
        self.fc1 = nn.Linear(3, 5)
        self.fc2 = nn.Linear(5, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

net = ComplexNet()

# Create a dummy dataset
inputs = torch.randn(100, 3)
labels = torch.randint(0, 2, (100,))

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.01)

# Weights before training
weights1_before = net.fc1.weight.data.numpy().copy()
weights2_before = net.fc2.weight.data.numpy().copy()

# Training loop
for epoch in range(100):
    optimizer.zero_grad()
    outputs = net(inputs)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

# Weights after training
weights1_after = net.fc1.weight.data.numpy().copy()
weights2_after = net.fc2.weight.data.numpy().copy()

# Plotting the weights
fig, axs = plt.subplots(2, 2, figsize=(12, 8))

axs[0, 0].imshow(weights1_before, cmap='viridis')
axs[0, 0].set_title('Input to Hidden Weights (Before Training)')

axs[0, 1].imshow(weights2_before, cmap='viridis')
axs[0, 1].set_title('Hidden to Output Weights (Before Training)')

axs[1, 0].imshow(weights1_after, cmap='viridis')
axs[1, 0].set_title('Input to Hidden Weights (After Training)')

axs[1, 1].imshow(weights2_after, cmap='viridis')
axs[1, 1].set_title('Hidden to Output Weights (After Training)')

for ax in axs.flat:
    ax.set(xlabel='Input Neurons', ylabel='Output Neurons')

plt.tight_layout()
plt.savefig('tutorial/training_weights.png')
