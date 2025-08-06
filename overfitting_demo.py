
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

# Create dummy training and validation datasets
train_inputs = torch.randn(100, 3)
train_labels = torch.randint(0, 2, (100,))
val_inputs = torch.randn(50, 3)
val_labels = torch.randint(0, 2, (50,))

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.01)

# Training loop
train_losses = []
val_losses = []
for epoch in range(500):
    # Training
    optimizer.zero_grad()
    outputs = net(train_inputs)
    loss = criterion(outputs, train_labels)
    loss.backward()
    optimizer.step()
    train_losses.append(loss.item())

    # Validation
    val_outputs = net(val_inputs)
    val_loss = criterion(val_outputs, val_labels)
    val_losses.append(val_loss.item())

# Plotting the losses
plt.figure(figsize=(8, 5))
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Overfitting: Training vs. Validation Loss')
plt.legend()
plt.savefig('tutorial/overfitting.png')
