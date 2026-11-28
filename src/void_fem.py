import numpy as np
from skfem import Basis, FacetBasis, MeshTri, BilinearForm, LinearForm, asm, condense, solve
from skfem.element import ElementTriP1, ElementVector
from skfem.helpers import sym_grad, ddot, trace
from .geometry import ellipse_matrix, clearance, observation_points
from .fem_utils import sample_tri_p1


def make_mesh(theta, radial=32, per_side=64):
    if clearance(theta) <= 0:
        raise ValueError("The hole must remain strictly inside the plate")
    q = np.linspace(-.5, .5, per_side, endpoint=False)
    outer = np.vstack([np.column_stack([q, np.full_like(q, -.5)]), np.column_stack([np.full_like(q, .5), q]),
                       np.column_stack([-q, np.full_like(q, .5)]), np.column_stack([np.full_like(q, -.5), -q])])
    center = np.asarray(theta)[:2]
    direction = outer-center
    local = np.linalg.solve(ellipse_matrix(theta), direction.T).T
    inner = center+direction/np.linalg.norm(local, axis=1, keepdims=True)
    fraction = np.linspace(0, 1, radial+1)**1.4
    points = (inner[None]+fraction[:, None, None]*(outer-inner)[None]).reshape(-1, 2)
    count = len(outer)
    points[-count:] = outer
    ring = np.arange(radial)[:, None]*count
    i = np.arange(count)[None]
    j = (i+1)%count
    a, b, c, d = ring+i, ring+j, ring+count+j, ring+count+i
    triangles = np.concatenate([np.stack([a, b, c], axis=-1).reshape(-1, 3),
                                np.stack([a, c, d], axis=-1).reshape(-1, 3)], axis=0)
    return MeshTri(np.ascontiguousarray(points.T), np.ascontiguousarray(triangles.T))


def assemble_system(theta, physics, radial=32, per_side=64):
    mesh = make_mesh(theta, radial, per_side)
    basis = Basis(mesh, ElementVector(ElementTriP1()), intorder=2)
    E, nu = physics["E"], physics["nu"]
    lam, mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))

    @BilinearForm
    def stiffness(u, v, w):
        eu, ev = sym_grad(u), sym_grad(v)
        return 2*mu*ddot(eu, ev)+lam*trace(eu)*trace(ev)

    @LinearForm
    def loading(v, w):
        return physics["traction"]*v[0]

    edge = FacetBasis(mesh, basis.elem, facets=mesh.facets_satisfying(lambda x: np.isclose(x[0], physics["xmax"])))
    K, f = asm(stiffness, basis), asm(loading, edge)
    fixed = basis.get_dofs(lambda x: np.isclose(x[0], physics["xmin"])).all()
    return mesh, basis, K, f, fixed


def solve_reference(theta, physics, radial=32, per_side=64):
    mesh, basis, K, f, fixed = assemble_system(theta, physics, radial, per_side)
    u = solve(*condense(K, f, D=fixed))
    residual = K@u-f
    free = np.setdiff1d(np.arange(basis.N), fixed)
    nodal_u = u[basis.nodal_dofs].T
    obs_x = observation_points()
    obs_u, _ = sample_tri_p1(mesh, nodal_u, obs_x.T)
    obs_u[np.isclose(obs_x[:, 0], physics["xmin"])] = 0.
    checks = dict(free_residual_max=float(np.max(np.abs(residual[free]))),
                  fixed_displacement_max=float(np.max(np.abs(u[fixed]))),
                  applied_force_x=float(f[basis.nodal_dofs[0]].sum()),
                  reaction_force_x=float(residual[np.intersect1d(fixed, basis.nodal_dofs[0])].sum()),
                  nodes=int(mesh.nvertices), elements=int(mesh.nelements), clearance=clearance(theta))
    return mesh, nodal_u, obs_x, obs_u, checks
