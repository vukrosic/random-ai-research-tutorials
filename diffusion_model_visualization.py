
import matplotlib.pyplot as plt
import numpy as np

def create_dummy_image(size=(64, 64)):
    """Creates a simple black-to-white gradient image."""
    img = np.zeros(size, dtype=np.float32)
    for i in range(size[0]):
        img[i, :] = np.linspace(0, 1, size[1])
    return img

def add_noise(image, noise_level=0.5):
    """Adds Gaussian noise to an image."""
    noise = np.random.normal(0, noise_level, image.shape)
    noisy_image = image + noise
    return np.clip(noisy_image, 0, 1), noise

def simulate_noise_prediction(actual_noise, prediction_accuracy=0.8):
    """
    Simulates a model's prediction of the noise.
    A real model would learn this. We simulate it by returning a version
    of the actual noise, with some added error.
    """
    error_noise = np.random.normal(0, 0.2, actual_noise.shape)
    predicted_noise = (prediction_accuracy * actual_noise) + ((1 - prediction_accuracy) * error_noise)
    return predicted_noise

def denoise_image(noisy_image, predicted_noise):
    """Subtracts the predicted noise from the noisy image."""
    denoised_image = noisy_image - predicted_noise
    return np.clip(denoised_image, 0, 1)

# --- Generate and Plot ---
original_image = create_dummy_image()
noisy_image, actual_noise = add_noise(original_image, noise_level=0.4)
predicted_noise = simulate_noise_prediction(actual_noise, prediction_accuracy=0.85)
denoised_image = denoise_image(noisy_image, predicted_noise)

fig, axs = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle('Visualizing a Single Denoising Step', fontsize=18, y=1.02)

axs[0].imshow(noisy_image, cmap='gray')
axs[0].set_title('1. Noisy Image (Input)')
axs[0].axis('off')

axs[1].imshow(actual_noise, cmap='gray')
axs[1].set_title('2. Actual Noise Added')
axs[1].axis('off')

axs[2].imshow(predicted_noise, cmap='gray')
axs[2].set_title("3. Model's Predicted Noise")
axs[2].axis('off')

axs[3].imshow(denoised_image, cmap='gray')
axs[3].set_title('4. Denoised Image (Output)')
axs[3].axis('off')

plt.tight_layout()
plt.savefig('tutorial/diffusion_model_prediction.png')
plt.close(fig)

print("Generated tutorial/diffusion_model_prediction.png")
