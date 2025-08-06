
import torch
import matplotlib.pyplot as plt
import numpy as np

x = torch.linspace(-10, 10, 100)

relu = torch.relu(x)
sigmoid = torch.sigmoid(x)
tanh = torch.tanh(x)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(x, relu)
plt.title('ReLU')

plt.subplot(1, 3, 2)
plt.plot(x, sigmoid)
plt.title('Sigmoid')

plt.subplot(1, 3, 3)
plt.plot(x, tanh)
plt.title('Tanh')

plt.tight_layout()
plt.savefig('tutorial/activation_functions.png')
