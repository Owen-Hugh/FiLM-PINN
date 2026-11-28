import json
from pathlib import Path
import numpy as np
import torch
from .geometry import ellipse_matrix, domain_points, hole_points, outer_points
from .networks import FieldNetwork
from .metrics import relative_l2


def theta_features(theta, config):
    low = theta.new_tensor(config["theta_low"][:4])
    high = theta.new_tensor(config["theta_high"][:4])
    scaled = 2*(theta[..., :4]-low)/(high-low)-1
    angle = theta[..., 4:5]*torch.pi/180
    return torch.cat([scaled, torch.sin(2*angle), torch.cos(2*angle)], dim=-1)


def make_model(config):
    return FieldNetwork("film", np.zeros((config["surrogate"]["batch_geometries"], 6)),
                        config["hidden_dim"], config["num_layers"], outputs=5)


def load_dataset(folder, config, split_name, device):
    folder = Path(folder)
    split = json.loads((folder/"split.json").read_text())
    settings = config["surrogate"]
    n, m, h = settings["pde_points"], settings["edge_points"], settings["hole_points"]
    base = torch.quasirandom.SobolEngine(2, scramble=True, seed=config["seed"]+19).draw(n).double()
    outer = torch.as_tensor(outer_points(m), dtype=torch.float64)[m:]
    phi = torch.arange(h, dtype=torch.float64)*2*torch.pi/h
    all_coords, all_u, all_features, all_weights, all_normals = [], [], [], [], []
    for name in split[split_name]:
        with np.load(folder/(name+".npz")) as z:
            theta = z["theta"].copy()
            center = torch.as_tensor(theta[:2], dtype=torch.float64)
            matrix = torch.as_tensor(ellipse_matrix(theta), dtype=torch.float64)
            pde, weights = domain_points(center, matrix, base)
            hole, normal = hole_points(center, matrix, phi)
            all_coords.append(torch.cat([pde, outer, hole, torch.as_tensor(z["X"], dtype=torch.float64)]))
            all_u.append(torch.as_tensor(z["U"], dtype=torch.float64))
            all_features.append(theta_features(torch.as_tensor(theta, dtype=torch.float64), config))
            all_weights.append(weights)
            all_normals.append(normal)
    return dict(coords=torch.stack(all_coords).to(device), u=torch.stack(all_u).to(device),
                features=torch.stack(all_features).to(device), weights=torch.stack(all_weights).to(device),
                normals=torch.stack(all_normals).to(device), names=split[split_name])


class SurrogateProblem:
    def __init__(self, config, normalization, dataset):
        self.config, self.p = config, config["physics"]
        self.data = dataset
        self.n = config["surrogate"]["pde_points"]
        self.m = config["surrogate"]["edge_points"]
        self.h = config["surrogate"]["hole_points"]
        batch = config["surrogate"]["batch_geometries"]
        self.coords = dataset["coords"][:batch].clone()
        self.features = dataset["features"][:batch].clone()
        self.weights = dataset["weights"][:batch].clone()
        self.normals = dataset["normals"][:batch].clone()
        self.targets = dataset["u"][:batch].clone()
        self.u_scale, self.s_scale = normalization["u_scale"], normalization["stress_scale"]
        E, nu = self.p["E"], self.p["nu"]
        self.lam, self.mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))

    def batch(self, indices):
        for key, target in [("coords", self.coords), ("features", self.features), ("weights", self.weights), ("normals", self.normals), ("u", self.targets)]:
            target.copy_(self.data[key][indices])

    def loss(self, model):
        n, m, h = self.n, self.m, self.h
        raw, jac = model.forward_with_jacobian(self.coords+.5, self.features, derivative_count=n)
        x = self.coords[:, :, 0]+.5
        u = self.u_scale*x[:, :, None]*raw[:, :, :2]
        stress = self.s_scale*raw[:, :, 2:]
        exx = self.u_scale*(raw[:, :n, 0]+x[:, :n]*jac[:, :, 0, 0])
        eyy = self.u_scale*x[:, :n]*jac[:, :, 1, 1]
        shear = self.u_scale*(x[:, :n]*jac[:, :, 0, 1]+raw[:, :n, 1]+x[:, :n]*jac[:, :, 1, 0])
        sigma = torch.stack([self.lam*(exx+eyy)+2*self.mu*exx, self.lam*(exx+eyy)+2*self.mu*eyy, self.mu*shear], dim=-1)
        mse = lambda v: v.square().sum(dim=-1).mean()
        squared_error = (u[:, n+3*m+h:]-self.targets).square().sum(dim=-1).mean(dim=-1)
        if self.config["surrogate"].get("data_normalization", "global") == "relative":
            denominator = self.targets.square().sum(dim=-1).mean(dim=-1).clamp_min(1.e-20)
            data = (squared_error/denominator).mean()
        else:
            data = squared_error.mean()/self.u_scale**2
        constitutive = mse((stress[:, :n]-sigma)/self.s_scale)
        density = .5*(sigma[..., 0]*exx+sigma[..., 1]*eyy+sigma[..., 2]*shear)
        energy = (density*self.weights).mean(dim=1)
        work = self.p["traction"]*u[:, n:n+m, 0].mean(dim=1)
        potential = ((energy-work)/(self.s_scale*self.u_scale)).mean()
        right = stress[:, n:n+m]
        boundary = ((right[..., 0]-self.p["traction"]).square()+right[..., 2].square()).mean()/self.s_scale**2
        free = stress[:, n+m:n+3*m]
        boundary = boundary+(free[..., 1].square()+free[..., 2].square()).mean()/self.s_scale**2
        s_hole = stress[:, n+3*m:n+3*m+h]
        nx, ny = self.normals[..., 0], self.normals[..., 1]
        hole = ((s_hole[..., 0]*nx+s_hole[..., 2]*ny).square()+(s_hole[..., 2]*nx+s_hole[..., 1]*ny).square()).mean()/self.s_scale**2
        total = self.config["surrogate"].get("data_weight", 1.)*data+potential+constitutive+boundary+hole
        return total, dict(data=data, potential=potential, constitutive=constitutive, boundary=boundary, hole=hole)

    @torch.no_grad()
    def evaluate(self, model, dataset):
        rows = []
        offset = self.n+3*self.m+self.h
        for i, name in enumerate(dataset["names"]):
            points = dataset["coords"][i:i+1, offset:]
            condition = dataset["features"][i:i+1]
            raw = model(points+.5, condition)
            u = self.u_scale*(points[..., :1]+.5)*raw[..., :2]
            pred, truth = u[0].cpu().numpy(), dataset["u"][i].cpu().numpy()
            boundary = np.any(np.isclose(np.abs(points[0].cpu().numpy()), .5), axis=1)
            rows.append(dict(case=name, u=relative_l2(pred, truth), boundary=relative_l2(pred[boundary], truth[boundary])))
        return rows
