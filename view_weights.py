
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Create a simple neural network
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(3, 5)
        self.fc2 = nn.Linear(5, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

net = Net()

# Get the weights
weights1 = net.fc1.weight.data.numpy()
weights2 = net.fc2.weight.data.numpy()

# Create and save the heatmaps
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
plt.savefig('weights_heatmap.png')

print("Heatmap image 'weights_heatmap.png' saved successfully.")
