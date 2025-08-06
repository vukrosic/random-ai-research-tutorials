
from manim import *
import torch
import torch.nn as nn

class NeuralNetwork(Scene):
    def construct(self):
        # Create a simple neural network
        class Net(nn.Module):
            def __init__(self):
                super(Net, self).__init__()
                self.fc1 = nn.Linear(3, 5)
                self.fc2 = nn.Linear(5, 2)

            def forward(self, x):
                x = torch.relu(self.fc1(x))
                x = self.fc2(x)
                return x

        net = Net()

        # Create layers
        input_layer = VGroup(*[Circle(radius=0.2, color=BLUE) for _ in range(3)]).arrange(DOWN, buff=0.5)
        hidden_layer = VGroup(*[Circle(radius=0.2, color=YELLOW) for _ in range(5)]).arrange(DOWN, buff=0.5)
        output_layer = VGroup(*[Circle(radius=0.2, color=GREEN) for _ in range(2)]).arrange(DOWN, buff=0.5)

        layers = VGroup(input_layer, hidden_layer, output_layer).arrange(RIGHT, buff=2)
        self.add(layers)

        # Create connections
        connections = VGroup()
        for n1 in input_layer:
            for n2 in hidden_layer:
                connections.add(Line(n1.get_center(), n2.get_center()))
        for n1 in hidden_layer:
            for n2 in output_layer:
                connections.add(Line(n1.get_center(), n2.get_center()))
        
        self.add(connections)

        # Create weight labels
        weights1 = VGroup()
        for i, n1 in enumerate(input_layer):
            for j, n2 in enumerate(hidden_layer):
                weight = net.fc1.weight[j, i].item()
                weights1.add(Text(f"{weight:.2f}", font_size=14).move_to((n1.get_center() + n2.get_center()) / 2))

        weights2 = VGroup()
        for i, n1 in enumerate(hidden_layer):
            for j, n2 in enumerate(output_layer):
                weight = net.fc2.weight[j, i].item()
                weights2.add(Text(f"{weight:.2f}", font_size=14).move_to((n1.get_center() + n2.get_center()) / 2))

        self.play(Create(connections), Write(weights1), Write(weights2))

        # Animate forward pass with activations
        input_data = torch.randn(3)
        h_pre = net.fc1(input_data)
        h = torch.relu(h_pre)
        output = net.fc2(h)

        # Animate input layer activation
        self.play(*[input_layer[i].animate.set_fill(color=WHITE, opacity=input_data[i].item()) for i in range(3)])

        # Animate hidden layer activation
        self.play(*[hidden_layer[i].animate.set_fill(color=WHITE, opacity=h[i].item()) for i in range(5)])

        # Animate output layer activation
        self.play(*[output_layer[i].animate.set_fill(color=WHITE, opacity=output[i].item()) for i in range(2)])

        self.wait(2)
