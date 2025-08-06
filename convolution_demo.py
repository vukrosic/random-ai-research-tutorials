
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

# Define a simple 2D input (e.g., a small grayscale image)
input_image = torch.tensor([
    [0., 0., 0., 0., 0.],
    [0., 1., 1., 1., 0.],
    [0., 1., 1., 1., 0.],
    [0., 1., 1., 1., 0.],
    [0., 0., 0., 0., 0.]
]).float().unsqueeze(0).unsqueeze(0) # Add batch and channel dimensions

# Define a simple 2D convolution kernel (e.g., an edge detector)
kernel = torch.tensor([
    [-1., -1., -1.],
    [-1.,  8., -1.],
    [-1., -1., -1.]
]).float().unsqueeze(0).unsqueeze(0) # Add output channel and input channel dimensions

# Perform convolution
output_feature_map = F.conv2d(input_image, kernel, padding=0)

# Convert to numpy for plotting
input_np = input_image.squeeze().numpy()
kernel_np = kernel.squeeze().numpy()
output_np = output_feature_map.squeeze().numpy()

# Plotting
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('2D Convolution Operation', fontsize=16)

axs[0].imshow(input_np, cmap='gray')
axs[0].set_title('Input Image')
axs[0].axis('off')

axs[1].imshow(kernel_np, cmap='gray')
axs[1].set_title('Convolution Kernel')
axs[1].axis('off')

axs[2].imshow(output_np, cmap='gray')
axs[2].set_title('Output Feature Map')
axs[2].axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('tutorial/convolution_operation.png')
