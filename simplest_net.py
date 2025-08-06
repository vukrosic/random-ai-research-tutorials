
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class SimplestNet(nn.Module):
    def __init__(self):
        super(SimplestNet, self).__init__()
        self.fc1 = nn.Linear(3, 2)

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
