import torch
from .pure_inverse_core import MixedElasticityNet


class SeededElasticityNet(MixedElasticityNet):
    def forward(self, xy):
        raw = self.net(xy)
        u = self.u_scale*(xy[:, :1]+.5)*raw[:, :2]
        return u, self.stress_scale*raw[:, 2:]


def import_field(field, u_scale, stress_scale):
    model = SeededElasticityNet(field.hidden_dim, field.num_layers, u_scale, stress_scale)
    model = model.to(device=field.output.weight.device, dtype=field.output.weight.dtype)
    with torch.no_grad():
        for index, layer in enumerate(field.layers):
            model.net[2*index].weight.copy_(layer.weight*(2 if index == 0 else 1))
            model.net[2*index].bias.copy_(layer.bias)
        model.net[-1].weight.copy_(field.output.weight)
        model.net[-1].bias.copy_(field.output.bias)
    return model
