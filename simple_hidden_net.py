
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class SimpleHiddenNet(nn.Module):
    def __init__(self):
        super(SimpleHiddenNet, self).__init__()
        self.fc1 = nn.Linear(3, 2)
        self.fc2 = nn.Linear(2, 2)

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
