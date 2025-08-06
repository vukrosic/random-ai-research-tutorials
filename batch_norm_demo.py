
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

class NetWithBatchNorm(nn.Module):
    def __init__(self):
        super(NetWithBatchNorm, self).__init__()
        self.fc1 = nn.Linear(3, 5)
        self.bn1 = nn.BatchNorm1d(5) # Batch Normalization layer
        self.fc2 = nn.Linear(5, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x) # Apply Batch Normalization
        x = torch.relu(x)
        x = self.fc2(x)
        return x

class NetWithoutBatchNorm(nn.Module):
    def __init__(self):
        super(NetWithoutBatchNorm, self).__init__()
        self.fc1 = nn.Linear(3, 5)
        self.fc2 = nn.Linear(5, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Create dummy training and validation datasets
train_inputs = torch.randn(100, 3)
train_labels = torch.randint(0, 2, (100,))

# Networks, loss, and optimizers
net_bn = NetWithBatchNorm()
net_no_bn = NetWithoutBatchNorm()

criterion = nn.CrossEntropyLoss()
optimizer_bn = optim.Adam(net_bn.parameters(), lr=0.01)
optimizer_no_bn = optim.Adam(net_no_bn.parameters(), lr=0.01)

# Training loops
losses_bn = []
losses_no_bn = []

for epoch in range(100):
    # Train with Batch Normalization
    optimizer_bn.zero_grad()
    outputs_bn = net_bn(train_inputs)
    loss_bn = criterion(outputs_bn, train_labels)
    loss_bn.backward()
    optimizer_bn.step()
    losses_bn.append(loss_bn.item())

    # Train without Batch Normalization
    optimizer_no_bn.zero_grad()
    outputs_no_bn = net_no_bn(train_inputs)
    loss_no_bn = criterion(outputs_no_bn, train_labels)
    loss_no_bn.backward()
    optimizer_no_bn.step()
    losses_no_bn.append(loss_no_bn.item())

# Plotting the losses
plt.figure(figsize=(8, 5))
plt.plot(losses_no_bn, label='Loss (No Batch Norm)', color='red')
plt.plot(losses_bn, label='Loss (With Batch Norm)', color='blue')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Effect of Batch Normalization on Training Loss')
plt.legend()
plt.savefig('tutorial/batch_norm_effect.png')
