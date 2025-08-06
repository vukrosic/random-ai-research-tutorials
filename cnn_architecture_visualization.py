
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_layer(ax, x, y, width, height, label, color='lightblue', alpha=1.0):
    rect = patches.Rectangle((x, y), width, height, linewidth=1, edgecolor='black', facecolor=color, alpha=alpha)
    ax.add_patch(rect)
    ax.text(x + width/2, y + height/2, label, ha='center', va='center', fontsize=10, weight='bold')

def draw_arrow(ax, x1, y1, x2, y2, text=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8))
    if text:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.05, text, ha='center', va='bottom', fontsize=9)

fig, ax = plt.subplots(figsize=(12, 6))
ax.set_xlim(0, 12)
ax.set_ylim(0, 6)
ax.axis('off')

# Input Image
draw_layer(ax, 0.5, 2.5, 1.5, 1.5, 'Input Image', color='lightgreen')

# Convolutional Layer 1
draw_arrow(ax, 2, 3.25, 3, 3.25, 'Convolution')
draw_layer(ax, 3, 2.75, 1, 1, 'Conv1', color='lightcoral')

# ReLU 1
draw_arrow(ax, 4, 3.25, 5, 3.25, 'ReLU')
draw_layer(ax, 5, 2.75, 0.8, 0.8, 'ReLU1', color='orange')

# Pooling Layer 1
draw_arrow(ax, 5.8, 3.15, 6.8, 3.15, 'Pooling')
draw_layer(ax, 6.8, 2.95, 0.6, 0.6, 'Pool1', color='purple')

# Convolutional Layer 2
draw_arrow(ax, 7.4, 3.05, 8.4, 3.05, 'Convolution')
draw_layer(ax, 8.4, 2.85, 0.8, 0.8, 'Conv2', color='lightcoral')

# ReLU 2
draw_arrow(ax, 9.2, 3.25, 10.2, 3.25, 'ReLU')
draw_layer(ax, 10.2, 2.75, 0.6, 0.6, 'ReLU2', color='orange')

# Fully Connected Layer
draw_arrow(ax, 10.8, 3.05, 11.5, 3.05, 'Flatten & FC')
draw_layer(ax, 11.5, 2.5, 0.5, 1.5, 'Output', color='skyblue')

ax.text(11.75, 3.25, 'Classification', ha='center', va='center', fontsize=9, rotation=90)

plt.title('Simplified CNN Architecture', fontsize=18)
plt.tight_layout()
plt.savefig('tutorial/cnn_architecture.png')
plt.close(fig)

print("Generated tutorial/cnn_architecture.png")
