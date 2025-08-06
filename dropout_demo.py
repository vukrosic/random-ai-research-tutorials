
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

class NetWithDropout(nn.Module):
    def __init__(self):
        super(NetWithDropout, self).__init__()
        self.fc1 = nn.Linear(3, 5)
        self.dropout = nn.Dropout(0.5) # Dropout layer with 50% dropout rate
        self.fc2 = nn.Linear(5, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x) # Apply dropout
        x = self.fc2(x)
        return x

class NetWithoutDropout(nn.Module):
    def __init__(self):
        super(NetWithoutDropout, self).__init__()
        self.fc1 = nn.Linear(3, 5)
        self.fc2 = nn.Linear(5, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Create dummy training and validation datasets
train_inputs = torch.randn(100, 3)
train_labels = torch.randint(0, 2, (100,))
val_inputs = torch.randn(50, 3)
val_labels = torch.randint(0, 2, (50,))

# Networks, loss, and optimizers
net_dropout = NetWithDropout()
net_no_dropout = NetWithoutDropout()

criterion = nn.CrossEntropyLoss()
optimizer_dropout = optim.Adam(net_dropout.parameters(), lr=0.01)
optimizer_no_dropout = optim.Adam(net_no_dropout.parameters(), lr=0.01)

# Training loops
val_losses_dropout = []
val_losses_no_dropout = []

for epoch in range(500):
    # Train with dropout
    net_dropout.train() # Set model to training mode
    optimizer_dropout.zero_grad()
    outputs_dropout = net_dropout(train_inputs)
    loss_dropout = criterion(outputs_dropout, train_labels)
    loss_dropout.backward()
    optimizer_dropout.step()

    # Validate with dropout network (set to eval mode)
    net_dropout.eval() # Set model to evaluation mode
    with torch.no_grad():
        val_outputs_dropout = net_dropout(val_inputs)
        val_loss_dropout = criterion(val_outputs_dropout, val_labels)
        val_losses_dropout.append(val_loss_dropout.item())

    # Train without dropout
    net_no_dropout.train()
    optimizer_no_dropout.zero_grad()
    outputs_no_dropout = net_no_dropout(train_inputs)
    loss_no_dropout = criterion(outputs_no_dropout, train_labels)
    loss_no_dropout.backward()
    optimizer_no_dropout.step()

    # Validate without dropout network
    net_no_dropout.eval()
    with torch.no_grad():
        val_outputs_no_dropout = net_no_dropout(val_inputs)
        val_loss_no_dropout = criterion(val_outputs_no_dropout, val_labels)
        val_losses_no_dropout.append(val_loss_no_dropout.item())

# Plotting the losses
plt.figure(figsize=(8, 5))
plt.plot(val_losses_no_dropout, label='Validation Loss (No Dropout)', color='red')
plt.plot(val_losses_dropout, label='Validation Loss (With Dropout)', color='blue')
plt.xlabel('Epoch')
plt.ylabel('Validation Loss')
plt.title('Effect of Dropout on Validation Loss')
plt.legend()
plt.savefig('tutorial/dropout_effect.png')
