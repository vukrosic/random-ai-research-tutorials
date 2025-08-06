
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# --- Mean Squared Error (MSE) --- 
# True values
y_true_mse = torch.tensor([1.0, 2.0, 3.0])
# Predicted values
y_pred_mse = torch.tensor([1.2, 1.8, 3.5])

mse_loss_fn = nn.MSELoss()
mse_loss = mse_loss_fn(y_pred_mse, y_true_mse)
print(f"MSE Loss: {mse_loss.item():.4f}")

# Visualize MSE
predictions = np.linspace(0, 5, 100)
true_value = 2.5
mse_values = [(p - true_value)**2 for p in predictions]

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(predictions, mse_values)
plt.axvline(x=true_value, color='r', linestyle='--', label='True Value')
plt.title('Mean Squared Error (MSE)')
plt.xlabel('Predicted Value')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# --- Binary Cross-Entropy (BCE) --- 
# True labels (0 or 1)
y_true_bce = torch.tensor([1.0, 0.0, 1.0])
# Predicted probabilities (between 0 and 1)
y_pred_bce = torch.tensor([0.9, 0.1, 0.8])

bce_loss_fn = nn.BCELoss()
bce_loss = bce_loss_fn(y_pred_bce, y_true_bce)
print(f"BCE Loss: {bce_loss.item():.4f}")

# Visualize BCE
probabilities = np.linspace(0.001, 0.999, 100) # Avoid log(0)
bce_loss_for_true_1 = [-np.log(p) for p in probabilities]
bce_loss_for_true_0 = [-np.log(1 - p) for p in probabilities]

plt.subplot(1, 2, 2)
plt.plot(probabilities, bce_loss_for_true_1, label='True Label = 1')
plt.plot(probabilities, bce_loss_for_true_0, label='True Label = 0', linestyle='--')
plt.title('Binary Cross-Entropy (BCE)')
plt.xlabel('Predicted Probability')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('tutorial/loss_functions.png')
