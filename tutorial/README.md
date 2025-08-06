# Neural Network Tutorial: From Simple to Complex

This tutorial will guide you through the process of building and understanding neural networks, starting with the simplest possible network and gradually adding complexity.

## 1. The Simplest Neural Network: Input to Output

Let's start with a neural network that has a direct connection from the input layer to the output layer, with no hidden layers. This is the most basic form of a neural network.

### The Code

Here is the Python code to create this simple network using PyTorch:

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class SimplestNet(nn.Module):
    def __init__(self):
        super(SimplestNet, self).__init__()
        self.fc1 = nn.Linear(3, 2)  # Direct connection from 3 input neurons to 2 output neurons

    def forward(self, x):
        x = self.fc1(x)
        return x

net = SimplestNet()

weights = net.fc1.weight.data.numpy()

plt.figure(figsize=(5, 4))
plt.imshow(weights, cmap='viridis')
plt.title('Weights: Input to Output Layer')
plt.xlabel('Input Neurons')
plt.ylabel('Output Neurons')
plt.colorbar()
plt.savefig('tutorial/simplest_net_weights.png')
```

### The Weights

The weights in this network represent the strength of the connection between each input neuron and each output neuron. The heatmap below visualizes these weights. In this case, we have a 2x3 matrix of weights, corresponding to the connections from our 3 input neurons to our 2 output neurons.

![Simplest Network Weights](simplest_net_weights.png)

## 2. Adding a Hidden Layer

Now, let's add a single hidden layer with two neurons to our network. This introduces a non-linear transformation between the input and output, allowing the network to learn more complex patterns.

### The Code

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class SimpleHiddenNet(nn.Module):
    def __init__(self):
        super(SimpleHiddenNet, self).__init__()
        self.fc1 = nn.Linear(3, 2)  # Input to Hidden
        self.fc2 = nn.Linear(2, 2)  # Hidden to Output

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

net = SimpleHiddenNet()

weights1 = net.fc1.weight.data.numpy()
weights2 = net.fc2.weight.data.numpy()

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(weights1, cmap='viridis')
plt.title('Weights: Input to Hidden Layer')
plt.xlabel('Input Neurons')
plt.ylabel('Hidden Neurons')
plt.colorbar()

plt.subplot(1, 2, 2)
plt.imshow(weights2, cmap='viridis')
plt.title('Weights: Hidden to Output Layer')
plt.xlabel('Hidden Neurons')
plt.ylabel('Output Neurons')
plt.colorbar()

plt.tight_layout()
plt.savefig('tutorial/simple_hidden_net_weights.png')
```

### The Weights

Now we have two sets of weights: one for the connections from the input layer to the hidden layer, and another for the connections from the hidden layer to the output layer. The heatmaps below show these two sets of weights.

![Simple Hidden Network Weights](simple_hidden_net_weights.png)

## 3. A More Complex Network

Finally, let's look at a network with a larger hidden layer, similar to the one in our first animation. This allows for even more complex representations to be learned.

### The Code

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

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

weights1 = net.fc1.weight.data.numpy()
weights2 = net.fc2.weight.data.numpy()

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(weights1, cmap='viridis')
plt.title('Weights: Input to Hidden Layer')
plt.xlabel('Input Neurons')
plt.ylabel('Hidden Neurons')
plt.colorbar()

plt.subplot(1, 2, 2)
plt.imshow(weights2, cmap='viridis')
plt.title('Weights: Hidden to Output Layer')
plt.xlabel('Hidden Neurons')
plt.ylabel('Output Neurons')
plt.colorbar()

plt.tight_layout()
plt.savefig('tutorial/complex_net_weights.png')
```

### The Weights

With a larger hidden layer (5 neurons), the network has more parameters, which allows it to learn more intricate patterns in the data. The heatmaps below show the weights for this more complex network.

![Complex Network Weights](complex_net_weights.png)

## 4. Training the Network: How Weights Change

So far, we've only looked at the initial, random weights of our networks. The real power of a neural network comes from its ability to *learn* from data. This learning process involves adjusting the weights to minimize a *loss function*, which measures how well the network is performing on a given task.

We'll use a simple dataset and train our complex network for a few epochs. We will then visualize the weights before and after training to see how they have changed.

### The Code

Here is the Python code to train the network and visualize the weights:

```python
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
```

### The Weights Before and After Training

By comparing the weight heatmaps before and after training, we can see how the network has adjusted its parameters to better fit the data. The changes might be subtle after only a few epochs, but they are the foundation of how neural networks learn.

![Training Weights](training_weights.png)