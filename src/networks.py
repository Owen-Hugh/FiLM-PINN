import math
import torch
from torch import nn


class GroupedLinear(nn.Module):
    def __init__(self, groups, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(groups, inputs, outputs))
        self.bias = nn.Parameter(torch.zeros(groups, 1, outputs))
        nn.init.normal_(self.weight, std=math.sqrt(2 / (inputs + outputs)))

    def forward(self, inputs):
        return torch.bmm(inputs, self.weight) + self.bias


class FieldNetwork(nn.Module):
    def __init__(self, model, conditions, hidden_dim=64, num_layers=5, outputs=2):
        super().__init__()
        self.model = model
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        conditions = torch.as_tensor(conditions, dtype=torch.float64)
        self.register_buffer("conditions", conditions)
        groups = len(conditions)
        dims = [2] + [hidden_dim] * num_layers
        if model == "xpinn":
            self.layers = nn.ModuleList([GroupedLinear(groups, a, b) for a, b in zip(dims[:-1], dims[1:])])
            self.output = GroupedLinear(groups, hidden_dim, outputs)
        elif model in {"film", "plain", "adapter"}:
            self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
            self.output = nn.Linear(hidden_dim, outputs)
            if model == "film":
                self.generator = nn.Sequential(nn.Linear(conditions.shape[1], hidden_dim), nn.Tanh(),
                                               nn.Linear(hidden_dim, 2 * num_layers * hidden_dim))
            if model == "adapter":
                self.adapters = nn.Parameter(torch.zeros(groups, num_layers, 2, hidden_dim))
            for layer in [*self.layers, self.output]:
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
            if model == "film":
                nn.init.zeros_(self.generator[-1].weight)
                nn.init.zeros_(self.generator[-1].bias)
        else:
            raise ValueError(model)

    def modulation(self, conditions=None):
        if self.model == "film":
            condition = self.conditions if conditions is None else conditions
            return self.generator(condition).view(len(condition), self.num_layers, 2, self.hidden_dim)
        if self.model == "adapter":
            return self.adapters
        return None

    def forward(self, points, conditions=None):
        h = points * 2 - 1
        modulation = self.modulation(conditions)
        for i, layer in enumerate(self.layers):
            h = torch.tanh(layer(h))
            if modulation is not None:
                h = h * (1 + modulation[:, i, 0, None, :]) + modulation[:, i, 1, None, :]
        return self.output(h)

    def forward_with_jacobian(self, points, conditions=None, derivative_count=None):
        n = points.shape[1]
        count = n if derivative_count is None else derivative_count
        derivative_x = torch.zeros_like(points[:, :count])
        derivative_y = torch.zeros_like(points[:, :count])
        derivative_x[:, :, 0] = 2
        derivative_y[:, :, 1] = 2
        state = torch.cat([points*2-1, derivative_x, derivative_y], dim=1)
        modulation = self.modulation(conditions)
        for i, layer in enumerate(self.layers):
            z = layer(state)
            h = torch.tanh(z[:, :n])
            derivatives = (z[:, n:]-layer.bias)*torch.cat([1-h[:, :count].square(), 1-h[:, :count].square()], dim=1)
            if modulation is not None:
                gamma = 1+modulation[:, i, 0, None, :]
                h = h*gamma+modulation[:, i, 1, None, :]
                derivatives = derivatives*gamma
            state = torch.cat([h, derivatives], dim=1)
        output = self.output(state)
        derivatives = output[:, n:]-self.output.bias
        return output[:, :n], torch.stack([derivatives[:, :count], derivatives[:, count:]], dim=-1)

    @torch.no_grad()
    def fold_condition(self, condition):
        if self.model != "film" or condition.shape[0] != 1:
            raise ValueError("One FiLM condition is required")
        factors = self.modulation(condition)[0]
        plain = FieldNetwork("plain", [[0.]], self.hidden_dim, self.num_layers, self.output.out_features)
        plain = plain.to(device=self.output.weight.device, dtype=self.output.weight.dtype)
        for i, (source, destination) in enumerate(zip(self.layers, plain.layers)):
            if i == 0:
                destination.weight.copy_(source.weight)
                destination.bias.copy_(source.bias)
            else:
                destination.weight.copy_(source.weight*(1+factors[i-1, 0])[None])
                destination.bias.copy_(source.bias+source.weight@factors[i-1, 1])
        plain.output.weight.copy_(self.output.weight*(1+factors[-1, 0])[None])
        plain.output.bias.copy_(self.output.bias+self.output.weight@factors[-1, 1])
        return plain
