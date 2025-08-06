
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

# Generate a range of input values
x = torch.linspace(-5, 5, 1000)

# Calculate outputs for each activation function
relu_out = F.relu(x)
sigmoid_out = torch.sigmoid(x)
tanh_out = torch.tanh(x)
leaky_relu_out = F.leaky_relu(x, negative_slope=0.01)
elu_out = F.elu(x)
softplus_out = F.softplus(x)

# Create the plots
fig, axs = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Activation Functions: Input-Output Transformation', fontsize=16)

axs[0, 0].plot(x.numpy(), relu_out.numpy())
axs[0, 0].set_title('ReLU')
axs[0, 0].grid(True)

axs[0, 1].plot(x.numpy(), sigmoid_out.numpy())
axs[0, 1].set_title('Sigmoid')
axs[0, 1].grid(True)

axs[0, 2].plot(x.numpy(), tanh_out.numpy())
axs[0, 2].set_title('Tanh')
axs[0, 2].grid(True)

axs[1, 0].plot(x.numpy(), leaky_relu_out.numpy())
axs[1, 0].set_title('Leaky ReLU (alpha=0.01)')
axs[1, 0].grid(True)

axs[1, 1].plot(x.numpy(), elu_out.numpy())
axs[1, 1].set_title('ELU')
axs[1, 1].grid(True)

axs[1, 2].plot(x.numpy(), softplus_out.numpy())
axs[1, 2].set_title('Softplus')
axs[1, 2].grid(True)

for ax in axs.flat:
    ax.set(xlabel='Input (x)', ylabel='Output (f(x))')

plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap
plt.savefig('tutorial/simple_activation_functions.png')
