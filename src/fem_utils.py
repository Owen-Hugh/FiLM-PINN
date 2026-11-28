import numpy as np
from matplotlib.tri import Triangulation, LinearTriInterpolator


def sample_tri_p1(mesh, nodal_u, points, batch=128):
    triangulation = Triangulation(mesh.p[0], mesh.p[1], mesh.t.T)
    finder = triangulation.get_trifinder()
    interpolators = [LinearTriInterpolator(triangulation, nodal_u[:, component]) for component in range(nodal_u.shape[1])]
    displacement, elements = [], []
    low, high = mesh.p.min(axis=1)[:, None], mesh.p.max(axis=1)[:, None]
    extent = high-low
    for start in range(0, points.shape[1], batch):
        coords = points[:, start:start+batch]
        coords = np.where(np.abs(coords-low) < 1.e-13*extent, low+1.e-12*extent, coords)
        coords = np.where(np.abs(coords-high) < 1.e-13*extent, high-1.e-12*extent, coords)
        labels = finder(*coords)
        if np.any(labels < 0):
            raise ValueError("An interpolation point lies outside the finite-element mesh")
        elements.append(labels)
        displacement.append(np.column_stack([np.asarray(interpolator(*coords)) for interpolator in interpolators]))
    return np.vstack(displacement), np.concatenate(elements)
