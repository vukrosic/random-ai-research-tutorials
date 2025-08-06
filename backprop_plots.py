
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
