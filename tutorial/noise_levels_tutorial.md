
# Understanding Noise Levels: Gaussian Noise Visualization

Noise is an inherent part of real-world data. In the context of diffusion models and many other machine learning applications, understanding different types and levels of noise is crucial. Here, we'll focus on **Gaussian noise**, which is characterized by its mean and standard deviation.

## Gaussian Noise Parameters

*   **Mean (μ):** This determines the central value of the noise. For our visualization, we'll keep the mean at 0, meaning the noise is centered around zero.
*   **Standard Deviation (σ):** This controls the spread or intensity of the noise. A higher standard deviation means more intense and visible noise.

## The Code

Here is the Python code to generate images with varying levels of Gaussian noise applied to a simple base image. We'll use different standard deviations to illustrate the effect.

```python
import matplotlib.pyplot as plt
import numpy as np

def create_base_image(size=(64, 64)):
    # Create a simple gradient image as our base
    img = np.zeros(size, dtype=np.float32)
    for i in range(size[0]):
        img[i, :] = np.linspace(0, 1, size[1])
    return img

def add_gaussian_noise(image, mean=0, std_dev=0.1):
    noise = np.random.normal(mean, std_dev, image.shape)
    noisy_image = image + noise
    return np.clip(noisy_image, 0, 1) # Clip values to stay within image range [0, 1]

# Create the base image
base_image = create_base_image()

# Define different standard deviations for noise
std_devs = [0.0, 0.05, 0.1, 0.2, 0.4]

# Plotting
fig, axs = plt.subplots(1, len(std_devs), figsize=(15, 3))
fig.suptitle('Gaussian Noise Levels (Mean = 0)', fontsize=16)

for i, std_dev in enumerate(std_devs):
    if std_dev == 0.0:
        noisy_img = base_image
        title = 'Original (No Noise)'
    else:
        noisy_img = add_gaussian_noise(base_image, std_dev=std_dev)
        title = f'Std Dev = {std_dev:.2f}'
    
    axs[i].imshow(noisy_img, cmap='gray')
    axs[i].set_title(title)
    axs[i].axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('tutorial/gaussian_noise_levels.png')
plt.close(fig)
```

## The Visualizations

Below, you can see the base image with increasing levels of Gaussian noise applied. As the standard deviation increases, the noise becomes more pronounced, gradually obscuring the original image content.

![Gaussian Noise Levels](gaussian_noise_levels.png)
