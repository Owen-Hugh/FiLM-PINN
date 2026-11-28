import time
import numpy as np
import torch
from torch import nn
from .geometry import geometry_from_raw, raw_from_theta, theta_from_raw, admissibility, sample_geometries
from .void_surrogate import theta_features
from .optimization import CapturedLoss


def features_from_raw(raw, config, bounds=None):
    center, matrix = geometry_from_raw(raw)
    mean = .5*(matrix[..., 0, 0]+matrix[..., 1, 1])
    d1 = .5*(matrix[..., 0, 0]-matrix[..., 1, 1])
    d2 = matrix[..., 0, 1]
    radius = torch.sqrt(d1.square()+d2.square()+1.e-20)
    geometry = torch.cat([center, (mean+radius)[..., None], (mean-radius)[..., None]], dim=-1)
    low, high = (raw.new_tensor(config["theta_low"][:4]), raw.new_tensor(config["theta_high"][:4])) if bounds is None else bounds
    return torch.cat([2*(geometry-low)/(high-low)-1, (d2/radius)[..., None], (d1/radius)[..., None]], dim=-1)


class GeometryInitializer(nn.Module):
    def __init__(self, field, raw):
        super().__init__()
        self.field = field
        for p in self.field.parameters():
            p.requires_grad_(False)
        self.raw = nn.Parameter(raw)


class InitializerProblem:
    def __init__(self, obs_x, obs_u, config, u_scale, device):
        self.config, self.u_scale = config, u_scale
        count = config["initializer"]["restarts"]
        self.coords = torch.as_tensor(obs_x, dtype=torch.float64, device=device)[None].expand(count, -1, -1).clone()
        self.target = torch.as_tensor(obs_u, dtype=torch.float64, device=device)[None]
        self.denominator = self.target.square().sum(dim=-1).mean().clamp_min(1.e-20)
        self.bounds = (self.coords.new_tensor(config["theta_low"][:4]), self.coords.new_tensor(config["theta_high"][:4]))

    def residuals(self, model):
        features = features_from_raw(model.raw, self.config, self.bounds)
        raw = model.field(self.coords+.5, features)
        pred = self.u_scale*(self.coords[..., :1]+.5)*raw[..., :2]
        observation = (pred-self.target).square().sum(dim=-1).mean(dim=-1)/self.denominator
        center, matrix = geometry_from_raw(model.raw)
        penalty = admissibility(center, matrix, margin=self.config["clearance"])
        return observation, penalty

    def loss(self, model):
        observation, penalty = self.residuals(model)
        total = observation+self.config["initializer"]["admissibility_weight"]*penalty
        return total.sum(), dict(observation=observation.mean(), admissibility=penalty.mean())


def initialize_geometry(field, obs_x, obs_u, config, u_scale, seed, capture=True):
    device = next(field.parameters()).device
    count = config["initializer"]["restarts"]
    candidates = sample_geometries(count, seed, config["theta_low"], config["theta_high"], config["clearance"])
    candidates[0] = [0., 0., .3, .15, 0.]
    raw = torch.as_tensor(np.stack([raw_from_theta(t) for t in candidates]), dtype=torch.float64, device=device)
    model = GeometryInitializer(field, raw)
    problem = InitializerProblem(obs_x, obs_u, config, u_scale, device)
    optimizer = torch.optim.Adam([model.raw], lr=config["initializer"]["lr"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    captured = CapturedLoss(model, problem) if capture and device.type == "cuda" else None
    best = torch.full((count,), float("inf"), device=device, dtype=torch.float64)
    best_raw = raw.clone()
    history = []
    steps = config["initializer"]["steps"]
    for step in range(steps+1):
        if step % 10 == 0 or step == steps:
            with torch.no_grad():
                residual, penalty = problem.residuals(model)
                score = residual+config["initializer"]["admissibility_weight"]*penalty
                better = score < best
                best_raw.copy_(torch.where(better[:, None], model.raw, best_raw))
                best.copy_(torch.minimum(score, best))
            if step % 100 == 0 or step == steps:
                history.append(dict(step=step, best_objective=float(best.min())))
        if step == steps:
            break
        if captured is None:
            optimizer.zero_grad(set_to_none=True)
            loss = problem.loss(model)[0]
            loss.backward()
        else:
            loss = captured()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite geometry objective")
        optimizer.step()
    with torch.no_grad():
        model.raw.copy_(best_raw)
        residual, penalty = problem.residuals(model)
        scores = residual+config["initializer"]["admissibility_weight"]*penalty
        chosen = int(torch.argmin(scores))
        best_theta = theta_from_raw(model.raw[chosen])
        features = features_from_raw(model.raw[chosen:chosen+1], config)
        plain_field = model.field.fold_condition(features)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    result = dict(theta=best_theta.tolist(), raw=best_raw[chosen].cpu().tolist(),
                  boundary_relative_l2=float(residual[chosen].sqrt()), admissibility=float(penalty[chosen]),
                  initialization_time_s=elapsed, selected_restart=chosen, start_theta=candidates.tolist(),
                  restart_boundary_relative_l2=residual.sqrt().cpu().tolist(), history=history)
    return plain_field, result
