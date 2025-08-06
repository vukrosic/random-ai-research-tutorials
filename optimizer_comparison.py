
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

# Create two identical networks
net_sgd = ComplexNet()
net_adam = ComplexNet()
net_adam.load_state_dict(net_sgd.state_dict()) # Ensure they start with the same weights

# Create a dummy dataset
inputs = torch.randn(100, 3)
labels = torch.randint(0, 2, (100,))

# Loss and optimizers
criterion = nn.CrossEntropyLoss()
optimizer_sgd = optim.SGD(net_sgd.parameters(), lr=0.01)
optimizer_adam = optim.Adam(net_adam.parameters(), lr=0.01)

# Training loops
losses_sgd = []
for epoch in range(100):
    optimizer_sgd.zero_grad()
    outputs = net_sgd(inputs)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer_sgd.step()
    losses_sgd.append(loss.item())

losses_adam = []
for epoch in range(100):
    optimizer_adam.zero_grad()
    outputs = net_adam(inputs)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer_adam.step()
    losses_adam.append(loss.item())

# Plotting the losses
plt.figure(figsize=(8, 5))
plt.plot(losses_sgd, label='SGD')
plt.plot(losses_adam, label='Adam')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Comparison: SGD vs. Adam')
plt.legend()
plt.savefig('tutorial/optimizer_comparison.png')
