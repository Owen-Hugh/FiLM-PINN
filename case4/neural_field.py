"""Transferred mixed PINN with an online energy-minimizing residual field."""
from pathlib import Path
import sys
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "legacy" / "Case4_Defect_Final"
DATA = OLD / "data" / "wide_hardaware_400theta_dataset_used_by_film"
BASE = OLD / "data" / "classic_default_baseline_from_aligned_schedule"


class FieldPrior:
    def __init__(self):
        sys.path.insert(0, str(OLD / "code"))
        import train_mixed_hybrid_film_field_wide_hardaware as original
        ck = torch.load(OLD / "runs/mixed_hybrid_film_field_wide_hardaware_400theta/best_mixed_film_model.pt", map_location="cpu")
        cfg = ck["config"]
        args = cfg["args"]
        self.net = original.MixedFiLMFieldNet(hidden_dim=args["hidden_dim"], num_layers=args["num_layers"],
                                               u_scale=cfg["u_scale"], stress_scale=cfg["stress_scale"]).float().eval()
        self.net.load_state_dict(ck["model_state_dict"])
        self.features = original.theta_features

    @torch.no_grad()
    def hidden(self, theta, xy):
        points = torch.as_tensor(xy, dtype=torch.float32)
        net = self.net
        # One geometry per field. Broadcast its modulation over the nodes.
        mod = net.condition_net(self.features(torch.as_tensor(theta, dtype=torch.float32))).reshape(net.num_layers, 2, -1)
        h = points
        for i, layer in enumerate([net.input_layer, *net.hidden_layers]):
            h = torch.tanh(layer(h) * (1 + mod[i, 0]) + mod[i, 1])
        return (points[:, :1]+.5)*h

    @torch.no_grad()
    def __call__(self, theta, xy):
        h = self.hidden(theta,xy)
        y = h @ self.net.output_layer.weight[:2].T
        y += torch.as_tensor(xy[:,:1]+.5,dtype=h.dtype)*self.net.output_layer.bias[:2]
        return (y*(self.net.u_scale/100.)).double().numpy()


def local_coords(xy, theta):
    x, y, a, b, deg = theta
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    dx, dy = (xy - [x, y]).T
    return (c * dx + s * dy) / a, (-s * dx + c * dy) / b


class Grid:
    def __init__(self, n=100):
        self.n = n
        axis = np.linspace(-.5, .5, n + 1)
        self.xy = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
        nodes = np.arange((n + 1)**2).reshape(n + 1, n + 1)
        a, b, c, d = [v.ravel() for v in (nodes[:-1,:-1], nodes[:-1,1:], nodes[1:,:-1], nodes[1:,1:])]
        self.tri = np.vstack([np.column_stack((a,b,d)), np.column_stack((a,c,d))])
        self.cent = self.xy[self.tri].mean(axis=1)
        self.dofs = (self.tri[:,:,None] * 2 + [0,1]).reshape(-1,6)
        self.ke = []
        mu, lam = 1/2.6, .3/(1.3*.4)
        D = np.array([[lam+2*mu,lam,0],[lam,lam+2*mu,0],[0,0,mu]])
        for tri in self.tri[::n*n]:
            p = self.xy[tri]
            g = np.linalg.inv(np.column_stack([np.ones(3),p]))[1:]
            B = np.zeros((3,6))
            B[0,::2], B[1,1::2], B[2,::2], B[2,1::2] = g[0], g[1], g[1], g[0]
            self.ke.append(B.T @ D @ B / (2*n*n))
        self.force = np.zeros(2 * len(self.xy))
        self.force[2*nodes[-1]] = .003/n
        self.force[2*nodes[-1,[0,-1]]] *= .5
        self.solid = self.assemble(np.ones(len(self.tri),dtype=bool))

    def assemble(self, mask):
        indices = self.dofs[mask]
        values = np.asarray(self.ke)[np.flatnonzero(mask)//(self.n**2)]
        size = 2*len(self.xy)
        return sparse.coo_matrix((values.ravel(), (np.repeat(indices,6,axis=1).ravel(),
                                  np.tile(indices,(1,6)).ravel())),shape=(size,size)).tocsr()

    def ids(self, xy):
        ij = np.rint((xy + .5)*self.n).astype(int)
        ids = ij[:,0]*(self.n+1)+ij[:,1]
        if not np.allclose(self.xy[ids],xy,atol=1e-8):
            raise ValueError("Sensor coordinates must be nodes of the observation grid.")
        return ids

    def residual_basis(self, theta, stride):
        # Bilinear coarse-grid hats plus fine nodal corrections near the hole.
        # Eliminate coarse/fine duplicates by retaining coarse nodes as masters.
        n = self.n
        if n % stride:
            raise ValueError("The coarse stride must divide the mesh size.")
        i, j = np.indices((n+1,n+1)).reshape(2,-1)
        xi, eta = local_coords(self.xy, theta)
        fine = (xi*xi + eta*eta < 1.55**2) | ((i < 9) & ((j < 12) | (j > n-12)))
        coarse = (i%stride == 0) & (j%stride == 0)
        master = (fine | coarse) & (i>0)
        m = np.cumsum(master)-1
        ids = np.flatnonzero(master)
        rows, cols, vals = [ids], [m[ids]], [np.ones(len(ids))]
        slaves = np.flatnonzero(~master & (i>0))
        fx, fy = (i[slaves]%stride)/stride, (j[slaves]%stride)/stride
        for di, wx in [(0,1-fx),(1,fx)]:
            for dj, wy in [(0,1-fy),(1,fy)]:
                ii = np.minimum(n,(i[slaves]//stride+di)*stride)
                jj = np.minimum(n,(j[slaves]//stride+dj)*stride)
                dest = ii*(n+1)+jj
                w = wx*wy
                use = (w>0) & master[dest]
                rows.append(slaves[use]); cols.append(m[dest[use]]); vals.append(w[use])
        P = sparse.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                              shape=(len(i),len(ids)))
        return sparse.kron(P,sparse.eye(2),format="csr")


class RitzField:
    """u = FiLM(theta,x) + P a. Train a by minimizing potential energy."""
    def __init__(self, grid, prior, theta, stride=4):
        self.grid, self.prior = grid, prior
        self.P = grid.residual_basis(theta,stride)
        self.solid_reduced = (self.P.T @ grid.solid @ self.P).tocsr()
        self.calls = 0

    def __call__(self, theta):
        self.calls += 1
        grid, P = self.grid, self.P
        xi, eta = local_coords(grid.cent,theta)
        deleted = grid.assemble(xi*xi+eta*eta<=1)
        K = self.solid_reduced - P.T @ deleted @ P
        # A master entirely inside the void has no stiffness.
        active = K.diagonal()>1.e-8
        u0 = self.prior(theta,grid.xy).ravel() if self.prior else np.zeros_like(grid.force)
        rhs = P.T @ (grid.force - grid.solid @ u0 + deleted @ u0)
        coeff = np.zeros(K.shape[0])
        coeff[active] = spsolve(K[active][:,active].tocsc(), rhs[active])
        return (u0 + P @ coeff).reshape(-1,2)
