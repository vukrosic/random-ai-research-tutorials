
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def create_dummy_image(size=(64, 64)):
    # Create a simple gradient image
    img = np.zeros(size, dtype=np.float32)
    for i in range(size[0]):
        img[i, :] = np.linspace(0, 1, size[1])
    return img

def add_noise(image, step, total_steps=100):
    # Gradually add more noise based on the step
    noise_level = step / total_steps
    noise = np.random.normal(0, noise_level * 0.5, image.shape) # Scale noise by step
    noisy_image = image + noise
    return np.clip(noisy_image, 0, 1)

def denoise_step(noisy_image, original_image, step, total_steps=100):
    # Simulate denoising: gradually reduce noise towards original
    denoise_factor = (total_steps - step) / total_steps
    denoised_image = noisy_image * denoise_factor + original_image * (1 - denoise_factor)
    return np.clip(denoised_image, 0, 1)

# Create a dummy image
original_image = create_dummy_image()

# --- Forward Diffusion Visualization ---
fig, axs = plt.subplots(1, 5, figsize=(15, 3))
fig.suptitle('Forward Diffusion: Adding Noise', fontsize=16)

axs[0].imshow(original_image, cmap='gray')
axs[0].set_title('Original')
axs[0].axis('off')

steps_to_show = [20, 40, 60, 99] # Steps for noisy images
noisy_images = []
for i, step in enumerate(steps_to_show):
    noisy_img = add_noise(original_image, step)
    axs[i+1].imshow(noisy_img, cmap='gray')
    axs[i+1].set_title(f'Step {step}')
    axs[i+1].axis('off')
    noisy_images.append(noisy_img)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('tutorial/diffusion_forward_process.png')
plt.close(fig)

# --- Reverse Diffusion Visualization ---
fig, axs = plt.subplots(1, 5, figsize=(15, 3))
fig.suptitle('Reverse Diffusion: Denoising and Generation', fontsize=16)

# Start with a very noisy image (simulating pure noise)
initial_noisy_image = add_noise(original_image, 99)
axs[0].imshow(initial_noisy_image, cmap='gray')
axs[0].set_title('Pure Noise')
axs[0].axis('off')

steps_to_show_reverse = [20, 40, 60, 99] # Steps for denoising
current_denoised_image = initial_noisy_image
for i, step in enumerate(steps_to_show_reverse):
    # In a real model, this would be predicted noise subtraction
    # Here, we simulate by moving towards the original image
    current_denoised_image = denoise_step(initial_noisy_image, original_image, step)
    axs[i+1].imshow(current_denoised_image, cmap='gray')
    axs[i+1].set_title(f'Step {step}')
    axs[i+1].axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('tutorial/diffusion_reverse_process.png')
plt.close(fig)
