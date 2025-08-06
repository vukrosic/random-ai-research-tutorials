
# Backpropagation: How Neural Networks Learn

Backpropagation is the core algorithm that allows neural networks to learn from data. It's essentially a method for efficiently calculating the gradients of the loss function with respect to the network's weights, which are then used by optimizers to update those weights.

Think of it as a two-step process: a **forward pass** to make predictions and calculate the error, and a **backward pass** to distribute that error back through the network to figure out how to adjust the weights.

## 1. The Forward Pass: Making a Prediction

In the forward pass, input data travels through the network, layer by layer, with each neuron performing a weighted sum of its inputs and applying an activation function. This process culminates in the network making a prediction.

![Forward Pass](backprop_forward_pass.png)

## 2. Calculating the Loss: How Wrong Are We?

After the prediction is made, a loss function compares the network's prediction to the actual target value. This gives us a single number representing how "wrong" the network's prediction was. A higher loss means a worse prediction.

![Loss Calculation](backprop_loss_calculation.png)

## 3. The Backward Pass: Distributing the Error (Gradients)

This is where backpropagation gets its name. The calculated loss is propagated backward through the network. At each layer, the algorithm calculates the *gradient* of the loss with respect to each weight. A gradient tells us how much a small change in a weight would affect the overall loss.

![Backward Pass (Gradients)](backprop_backward_pass.png)

## 4. Weight Update: Learning from Mistakes

Finally, the optimizer uses these gradients to adjust the network's weights. Weights that contributed more to the error are adjusted more significantly, in a direction that reduces the loss. This iterative process of forward pass, loss calculation, backward pass, and weight update is how a neural network learns.

![Weight Update](backprop_weight_update.png)

### The Code for Visualizations

```python
import matplotlib.pyplot as plt
import numpy as np

def draw_neuron(ax, x, y, label, color='skyblue'):
    circle = plt.Circle((x, y), 0.15, color=color, ec='black', lw=1)
    ax.add_artist(circle)
    ax.text(x, y, label, ha='center', va='center', fontsize=10)

def draw_connection(ax, x1, y1, x2, y2, weight_label=None, color='gray', linestyle='-', arrow_direction='forward'):
    if arrow_direction == 'forward':
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=color, lw=1, linestyle=linestyle))
    elif arrow_direction == 'backward':
        ax.annotate('', xy=(x1, y1), xytext=(x2, y2), arrowprops=dict(arrowstyle="->", color=color, lw=1, linestyle=linestyle))
    else:
        ax.plot([x1, x2], [y1, y2], color=color, linestyle=linestyle, lw=1)

    if weight_label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.05, weight_label, ha='center', va='bottom', fontsize=8, color='black')

# --- Image 1: Forward Pass ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.set_xlim(0, 3)
ax.set_ylim(0, 2)
ax.axis('off')

# Input Layer
draw_neuron(ax, 0.5, 1.5, 'Input 1', color='lightgreen')
draw_neuron(ax, 0.5, 0.5, 'Input 2', color='lightgreen')

# Hidden Layer
draw_neuron(ax, 1.5, 1.0, 'Hidden 1', color='skyblue')

# Output Layer
draw_neuron(ax, 2.5, 1.0, 'Output', color='lightcoral')

# Connections
draw_connection(ax, 0.5, 1.5, 1.5, 1.0, weight_label='W1')
draw_connection(ax, 0.5, 0.5, 1.5, 1.0, weight_label='W2')
draw_connection(ax, 1.5, 1.0, 2.5, 1.0, weight_label='W3')

ax.text(0.5, 0.1, 'Data flows forward', ha='center', fontsize=12, color='blue')
plt.savefig('tutorial/backprop_forward_pass.png')
plt.close(fig)

# --- Image 2: Loss Calculation ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.set_xlim(0, 3)
ax.set_ylim(0, 2)
ax.axis('off')

draw_neuron(ax, 0.5, 1.0, 'Prediction', color='lightcoral')
draw_neuron(ax, 1.5, 1.0, 'True Label', color='lightgreen')

ax.text(1.0, 1.5, 'Loss Function', ha='center', fontsize=12, bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="black", lw=1, alpha=0.6))
ax.text(2.5, 1.0, 'Loss Value', ha='center', fontsize=12, color='red')

draw_connection(ax, 0.5, 1.0, 1.5, 1.0, arrow_direction='none', color='black', linestyle='--')
draw_connection(ax, 1.5, 1.0, 2.5, 1.0, arrow_direction='forward', color='red')

ax.text(1.5, 0.1, 'Compare prediction to true value', ha='center', fontsize=12, color='blue')
plt.savefig('tutorial/backprop_loss_calculation.png')
plt.close(fig)

# --- Image 3: Backward Pass (Gradients) ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.set_xlim(0, 3)
ax.set_ylim(0, 2)
ax.axis('off')

# Input Layer
draw_neuron(ax, 0.5, 1.5, 'Input 1', color='lightgreen')
draw_neuron(ax, 0.5, 0.5, 'Input 2', color='lightgreen')

# Hidden Layer
draw_neuron(ax, 1.5, 1.0, 'Hidden 1', color='skyblue')

# Output Layer
draw_neuron(ax, 2.5, 1.0, 'Output', color='lightcoral')

# Connections (forward for context, backward for gradients)
draw_connection(ax, 0.5, 1.5, 1.5, 1.0, weight_label='W1', color='gray', linestyle='-')
draw_connection(ax, 0.5, 0.5, 1.5, 1.0, weight_label='W2', color='gray', linestyle='-')
draw_connection(ax, 1.5, 1.0, 2.5, 1.0, weight_label='W3', color='gray', linestyle='-')

# Gradients flowing backward
draw_connection(ax, 2.5, 1.0, 1.5, 1.0, arrow_direction='backward', color='red', linestyle='--')
draw_connection(ax, 1.5, 1.0, 0.5, 1.5, arrow_direction='backward', color='red', linestyle='--')
draw_connection(ax, 1.5, 1.0, 0.5, 0.5, arrow_direction='backward', color='red', linestyle='--')

ax.text(2.5, 0.1, 'Error gradients flow backward', ha='center', fontsize=12, color='blue')
plt.savefig('tutorial/backprop_backward_pass.png')
plt.close(fig)

# --- Image 4: Weight Update ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.set_xlim(0, 3)
ax.set_ylim(0, 2)
ax.axis('off')

# Input Layer
draw_neuron(ax, 0.5, 1.5, 'Input 1', color='lightgreen')
draw_neuron(ax, 0.5, 0.5, 'Input 2', color='lightgreen')

# Hidden Layer
draw_neuron(ax, 1.5, 1.0, 'Hidden 1', color='skyblue')

# Output Layer
draw_neuron(ax, 2.5, 1.0, 'Output', color='lightcoral')

# Connections (showing updated weights)
draw_connection(ax, 0.5, 1.5, 1.5, 1.0, weight_label='W1 (updated)', color='green', linestyle='-')
draw_connection(ax, 0.5, 0.5, 1.5, 1.0, weight_label='W2 (updated)', color='green', linestyle='-')
draw_connection(ax, 1.5, 1.0, 2.5, 1.0, weight_label='W3 (updated)', color='green', linestyle='-')

ax.text(1.5, 0.1, 'Weights adjusted to reduce error', ha='center', fontsize=12, color='blue')
plt.savefig('tutorial/backprop_weight_update.png')
plt.close(fig)
```
