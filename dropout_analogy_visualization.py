import matplotlib.pyplot as plt
import numpy as np

def draw_neural_net(ax, left, right, bottom, top, layer_sizes, node_colors=None, edge_props=None):
    """Draw a neural network cartoon."""
    n_layers = len(layer_sizes)
    v_spacing = (top - bottom)/float(max(layer_sizes))
    h_spacing = (right - left)/float(len(layer_sizes) - 1)

    # Nodes
    for n, layer_size in enumerate(layer_sizes):
        layer_top = v_spacing*(layer_size - 1)/2. + (top + bottom)/2.
        for m in range(layer_size):
            color = 'skyblue'
            if node_colors and n < len(node_colors) and m < len(node_colors[n]):
                color = node_colors[n][m]
            
            circle = plt.Circle((n*h_spacing + left, layer_top - m*v_spacing), v_spacing/4.,
                                color=color, ec='k', zorder=4)
            ax.add_artist(circle)

    # Edges
    for n, (layer_size_a, layer_size_b) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
        layer_top_a = v_spacing*(layer_size_a - 1)/2. + (top + bottom)/2.
        layer_top_b = v_spacing*(layer_size_b - 1)/2. + (top + bottom)/2.
        for m in range(layer_size_a):
            for o in range(layer_size_b):
                color = 'gray'
                alpha = 0.5
                if edge_props and (n, m, o) in edge_props:
                    color = edge_props[(n, m, o)].get('color', 'gray')
                    alpha = edge_props[(n, m, o)].get('alpha', 0.5)

                line = plt.Line2D([n*h_spacing + left, (n + 1)*h_spacing + left],
                                  [layer_top_a - m*v_spacing, layer_top_b - o*v_spacing], c=color, alpha=alpha)
                ax.add_artist(line)

# --- Create Visualization ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

layer_sizes = [3, 5, 2]

# --- Left Plot: Full Network ---
ax1.set_title('Full Network', fontsize=16)
draw_neural_net(ax1, .1, .9, .1, .9, layer_sizes)
ax1.axis('off')

# --- Right Plot: Network with Dropout ---
ax2.set_title('Network with Dropout', fontsize=16)

dropped_nodes = {1: [1, 3]} # Drop out neurons 1 and 3 in the hidden layer (layer 1)

node_colors = [['skyblue'] * size for size in layer_sizes]
edge_props = {}

for layer_idx, nodes in dropped_nodes.items():
    for node_idx in nodes:
        node_colors[layer_idx][node_idx] = 'lightgray'
        
        # Edges to the dropped node
        if layer_idx > 0:
            for prev_node_idx in range(layer_sizes[layer_idx - 1]):
                edge_props[(layer_idx - 1, prev_node_idx, node_idx)] = {'color': 'lightgray', 'alpha': 0.2}
        
        # Edges from the dropped node
        if layer_idx < len(layer_sizes) - 1:
            for next_node_idx in range(layer_sizes[layer_idx + 1]):
                edge_props[(layer_idx, node_idx, next_node_idx)] = {'color': 'lightgray', 'alpha': 0.2}

draw_neural_net(ax2, .1, .9, .1, .9, layer_sizes, node_colors=node_colors, edge_props=edge_props)
ax2.axis('off')

plt.tight_layout()
plt.savefig('tutorial/dropout_analogy.png')
plt.close(fig)

print("Generated tutorial/dropout_analogy.png")