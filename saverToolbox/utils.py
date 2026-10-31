import torch
import torch.nn as nn


class MatlabNN(nn.Module):
    """
    Feedforward ReLU network loaded from a MATLAB weight file in Sherlock.

    Usage: 
    ------------
    model = MatlabNN("weights.txt", offset=0.0, scale_factor=1.0, output_relu=True)
    y = model(x)  # x: torch.Tensor of shape (batch, no_of_inputs)

    File format (one float per line):
        no_of_inputs
        no_of_outputs
        no_of_hidden_layers  (H)
        hidden_size_1 ... hidden_size_H        (H lines)
        then for each layer:
            for each neuron j:
                w[j,0], w[j,1], ..., w[j,in-1]  (one per line)
                bias[j]

    Forward pass:
        g = network(x)          # ReLU after every layer
        y = (g - offset) * scale_factor

    Args:
        path         : path to the MATLAB weight file
        offset       : scalar output offset   (default 0.0)
        scale_factor : scalar output scale    (default 1.0)
        output_relu  : whether to apply ReLU after the final layer,
                       matching MATLAB's do_thresholding (default True)
    """

    def __init__(self, path: str, offset: float = 0.0,
                 scale_factor: float = 1.0, output_relu: bool = True):
        super().__init__()

        self.offset       = offset
        self.scale_factor = scale_factor

        layer_sizes, weights, biases = self._parse(path)
        self.layer_sizes = layer_sizes

        layers = []
        n_transitions = len(layer_sizes) - 1
        for l in range(n_transitions):
            linear = nn.Linear(layer_sizes[l], layer_sizes[l + 1])
            with torch.no_grad():
                linear.weight.copy_(torch.tensor(weights[l], dtype=torch.float32))
                linear.bias.copy_(torch.tensor(biases[l],   dtype=torch.float32))
            layers.append(linear)

            is_last = (l == n_transitions - 1)
            if not is_last or output_relu:
                layers.append(nn.ReLU())

        self.net = nn.Sequential(*layers)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.net(x)
        return (g - self.offset) * self.scale_factor

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _parse(path: str):
        with open(path, "r") as f:
            values = [float(line.strip()) for line in f if line.strip()]

        ptr = 0
        no_inputs        = int(values[ptr]); ptr += 1
        no_outputs       = int(values[ptr]); ptr += 1
        no_hidden_layers = int(values[ptr]); ptr += 1

        hidden_sizes = []
        for _ in range(no_hidden_layers):
            hidden_sizes.append(int(values[ptr])); ptr += 1

        layer_sizes = [no_inputs] + hidden_sizes + [no_outputs]

        weights, biases = [], []
        for l in range(len(layer_sizes) - 1):
            in_size, out_size = layer_sizes[l], layer_sizes[l + 1]
            W, b = [], []
            for j in range(out_size):
                W.append(values[ptr : ptr + in_size]); ptr += in_size
                b.append(values[ptr]);                 ptr += 1
            weights.append(W)
            biases.append(b)

        return layer_sizes, weights, biases