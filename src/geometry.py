import numpy as np
import torch


def ellipse_matrix(theta):
    theta = np.asarray(theta, dtype=float)
    angle = np.deg2rad(theta[4])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    return rotation@np.diag(theta[2:4])@rotation.T


def ellipse_level(points, theta):
    local = np.linalg.solve(ellipse_matrix(theta), (np.asarray(points)-np.asarray(theta)[:2]).T).T
    return np.sum(local*local, axis=-1)


def clearance(theta):
    extent = np.linalg.norm(ellipse_matrix(theta), axis=1)
    return float(np.min(.5-np.abs(np.asarray(theta)[:2])-extent))


def sample_geometries(count, seed, low, high, margin):
    rng = np.random.default_rng(seed)
    accepted = []
    attempts = 0
    while len(accepted) < count:
        theta = rng.uniform(low, high)
        attempts += 1
        if theta[2] >= theta[3] and clearance(theta) >= margin:
            accepted.append(theta)
        if attempts > max(count*10000, 10000):
            raise ValueError("Geometry bounds do not admit enough valid ellipses")
    return np.array(accepted)


def outer_points(n):
    q = (np.arange(n)+.5)/n-.5
    return np.vstack([np.column_stack([np.full(n, -.5), q]), np.column_stack([np.full(n, .5), q]),
                      np.column_stack([q, np.full(n, -.5)]), np.column_stack([q, np.full(n, .5)])])


def observation_points():
    side = np.array([-.49, -.38, -.27, -.16, -.05, .05, .16, .27, .38, .49])
    horizontal = np.array([-.5, -.39, -.28, -.17, -.06, .06, .17, .28, .39, .5])
    return np.vstack([np.column_stack([np.full(10, -.5), side]), np.column_stack([np.full(10, .5), side]),
                      np.column_stack([horizontal, np.full(10, -.5)]), np.column_stack([horizontal, np.full(10, .5)])])


def raw_from_theta(theta):
    theta = np.asarray(theta, dtype=float)
    matrix = ellipse_matrix(theta)
    mean = np.trace(matrix)/2
    d = np.array([(matrix[0, 0]-matrix[1, 1])/(2*mean), matrix[0, 1]/mean])/.8
    if np.dot(d, d) >= 1:
        raise ValueError("Ellipse aspect ratio exceeds the geometry parameterization")
    fraction = (mean-.04)/.38
    if not 0 < fraction < 1 or np.any(np.abs(theta[:2]) >= .25):
        raise ValueError("Ellipse lies outside the geometry parameterization")
    return np.r_[np.arctanh(theta[:2]/.25), np.log(fraction/(1-fraction)), d/np.sqrt(1-np.dot(d, d))]


def geometry_from_raw(raw):
    center = .25*torch.tanh(raw[..., :2])
    mean = .04+.38*torch.sigmoid(raw[..., 2])
    v = raw[..., 3:5]
    d = .8*v/torch.sqrt(1+v.square().sum(dim=-1, keepdim=True))
    matrix = mean[..., None, None]*torch.stack([torch.stack([1+d[..., 0], d[..., 1]], dim=-1),
                                              torch.stack([d[..., 1], 1-d[..., 0]], dim=-1)], dim=-2)
    return center, matrix


def theta_from_raw(raw):
    center, matrix = geometry_from_raw(raw)
    center, matrix = center.detach().cpu().numpy(), matrix.detach().cpu().numpy()
    values, vectors = np.linalg.eigh(matrix)
    major = vectors[..., :, 1]
    angle = (np.rad2deg(np.arctan2(major[..., 1], major[..., 0]))+90)%180-90
    angle = np.where(np.abs(values[..., 1]-values[..., 0]) < 1.e-12, 0., angle)
    return np.concatenate([center, values[..., 1:2], values[..., :1], angle[..., None]], axis=-1)


def admissibility(center, matrix, margin=.01):
    extent = matrix.square().sum(dim=-1).sqrt()
    return torch.relu(center.abs()+extent+margin-.5).square().sum(dim=-1)


def domain_points(center, matrix, base):
    angle = 2*torch.pi*base[..., 0]
    direction = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
    a, b, c = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 1, 1]
    determinant = a*c-b*b
    inverse = torch.stack([torch.stack([c, -b], dim=-1), torch.stack([-b, a], dim=-1)], dim=-2)/determinant[..., None, None]
    local = torch.einsum('...ij,...nj->...ni', inverse, direction)
    inner = local.square().sum(dim=-1).rsqrt()
    length = (.5-torch.sign(direction)*center[..., None, :])/direction.abs().clamp_min(1.e-12)
    outer = length.min(dim=-1).values
    span = (outer.square()-inner.square()).clamp_min(1.e-12)
    radius = torch.sqrt(inner.square()+base[..., 1]*span)
    coords = center[..., None, :]+radius[..., None]*direction
    weights = torch.pi*span
    return coords, weights


def hole_points(center, matrix, angles):
    unit = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    coords = center[..., None, :]+torch.einsum('...ij,nj->...ni', matrix, unit)
    a, b, c = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 1, 1]
    normal = torch.stack([c[..., None]*unit[:, 0]-b[..., None]*unit[:, 1],
                          -b[..., None]*unit[:, 0]+a[..., None]*unit[:, 1]], dim=-1)
    normal = -normal/normal.square().sum(dim=-1, keepdim=True).sqrt()
    return coords, normal


class DomainQuadrature:
    def __init__(self, order, device):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        q, w = (nodes+1)/2, weights/2
        s, t = np.meshgrid(q, q, indexing="ij")
        edge = np.vstack([np.column_stack([np.full(t.size, -.5), t.ravel()-.5]),
                          np.column_stack([np.full(t.size, .5), t.ravel()-.5]),
                          np.column_stack([t.ravel()-.5, np.full(t.size, -.5)]),
                          np.column_stack([t.ravel()-.5, np.full(t.size, .5)])])
        normals = np.repeat([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]], t.size, axis=0)
        self.edge = torch.as_tensor(edge, dtype=torch.float64, device=device)
        self.normals = torch.as_tensor(normals, dtype=torch.float64, device=device)
        self.radial = torch.as_tensor(np.tile(s.ravel(), 4), dtype=torch.float64, device=device)
        self.weights = torch.as_tensor(np.tile(np.outer(w, w).ravel(), 4), dtype=torch.float64, device=device)

    def __call__(self, center, matrix):
        vector = self.edge-center
        a, b, c = matrix[0, 0], matrix[0, 1], matrix[1, 1]
        local = torch.stack([c*vector[:, 0]-b*vector[:, 1], -b*vector[:, 0]+a*vector[:, 1]], dim=-1)/(a*c-b*b)
        inner_squared = local.square().sum(dim=-1).reciprocal()
        span = (1-inner_squared).clamp_min(1.e-12)
        factor = torch.sqrt(inner_squared+self.radial*span)
        points = center+factor[:, None]*vector
        distance = (vector*self.normals).sum(dim=-1)
        weights = .5*span*distance*self.weights
        return points, weights


def virtual_work(stress, points, weights):
    x, y = points[:, 0], points[:, 1]
    one, zero = torch.ones_like(x), torch.zeros_like(x)
    px, dx = [one, 2*x, 6*x*x-.5], [zero, 2*one, 12*x]
    py, dy = [one, 2*y, 6*y*y-.5, 20*y*y*y-3*y], [zero, 2*one, 12*y, 60*y*y-3]
    test_dx = torch.stack([(px[i]+(x+.5)*dx[i])*py[j] for i in range(3) for j in range(4)], dim=-1)
    test_dy = torch.stack([(x+.5)*px[i]*dy[j] for i in range(3) for j in range(4)], dim=-1)
    vx = (weights[:, None]*(stress[:, 0, None]*test_dx+stress[:, 2, None]*test_dy)).sum(dim=0)
    vy = (weights[:, None]*(stress[:, 2, None]*test_dx+stress[:, 1, None]*test_dy)).sum(dim=0)
    return vx, vy
