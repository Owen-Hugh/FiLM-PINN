import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from .void_fem import assemble_system
from .geometry import ellipse_matrix, raw_from_theta


def bounded_raw_from_theta(theta, margin=.003):
    raw = raw_from_theta(theta)
    matrix = ellipse_matrix(theta)
    mean = np.trace(matrix)/2
    shape = matrix/mean
    cap = min(.42, float(np.min((.5-margin-np.abs(theta[:2]))/np.linalg.norm(shape, axis=1))))
    fraction = (mean-.04)/(cap-.04)
    if not 0 < fraction < 1:
        raise ValueError("Initial ellipse is outside the admissible parameterization")
    raw[2] = np.log(fraction/(1-fraction))
    return raw


def theta_from_bounded_raw(raw, margin=.003):
    center = .25*np.tanh(raw[:2])
    d = .8*raw[3:5]/np.sqrt(1+np.dot(raw[3:5], raw[3:5]))
    shape = np.array([[1+d[0], d[1]], [d[1], 1-d[0]]])
    cap = min(.42, float(np.min((.5-margin-np.abs(center))/np.linalg.norm(shape, axis=1))))
    mean = .04+(cap-.04)/(1+np.exp(-raw[2]))
    values, vectors = np.linalg.eigh(mean*shape)
    angle = (np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))+90)%180-90
    if abs(values[1]-values[0]) < 1.e-12:
        angle = 0.
    return np.r_[center, values[1], values[0], angle]


def boundary_observation_operator(points, basis, radial, per_side):
    rows, columns, values = [], [], []
    count = 4*per_side
    for i, (x, y) in enumerate(points):
        if abs(y+.5) < 1.e-10:
            edge, position = 0, x+.5
        elif abs(x-.5) < 1.e-10:
            edge, position = 1, y+.5
        elif abs(y-.5) < 1.e-10:
            edge, position = 2, .5-x
        elif abs(x+.5) < 1.e-10:
            edge, position = 3, .5-y
        else:
            raise ValueError("Observations must be on the external boundary")
        index = position*per_side
        left = int(np.floor(index))
        fraction = index-left
        node = radial*count+(edge*per_side+left)%count
        next_node = radial*count+(edge*per_side+left+1)%count
        for component in range(2):
            rows.extend([2*i+component]*2)
            columns.extend([basis.nodal_dofs[component, node], basis.nodal_dofs[component, next_node]])
            values.extend([1-fraction, fraction])
    return coo_matrix((values, (rows, columns)), shape=(2*len(points), basis.N)).tocsr()


class EquilibriumSolver:
    def __init__(self, physics, observation_points, radial=32, per_side=64):
        self.physics, self.observation_points = physics, np.asarray(observation_points)
        self.radial, self.per_side = radial, per_side
        self.theta, self.operator = None, None
        self.assemblies, self.factorizations = 0, 0

    def assemble(self, theta):
        self.assemblies += 1
        return assemble_system(theta, self.physics, self.radial, self.per_side)

    def solve(self, theta, initial=None):
        theta = np.asarray(theta, dtype=float)
        if self.theta is not None and np.array_equal(theta, self.theta) and initial is None:
            return self.observed
        mesh, basis, stiffness, force, fixed = self.assemble(theta)
        free = np.setdiff1d(np.arange(basis.N), fixed)
        if self.operator is None:
            self.operator = boundary_observation_operator(self.observation_points, basis, self.radial, self.per_side)
        reduced = stiffness[free][:, free].tocsc()
        factor = splu(reduced)
        self.factorizations += 1
        self.theta, self.mesh, self.basis = theta.copy(), mesh, basis
        self.stiffness, self.force, self.fixed, self.free = stiffness, force, fixed, free
        self.factor = factor
        return self.project(initial)

    def project(self, initial=None):
        start = np.zeros(self.basis.N)
        if initial is not None:
            start[self.basis.nodal_dofs] = initial(self.theta, self.mesh.p.T).T
            start[self.fixed] = 0.
        correction = np.zeros_like(start)
        correction[self.free] = self.factor.solve((self.force-self.stiffness@start)[self.free])
        displacement = start+correction
        residual = self.stiffness@displacement-self.force
        self.displacement, self.initial, self.correction = displacement, start, correction
        self.observed = np.asarray(self.operator@displacement).reshape(-1, 2)
        self.equilibrium_residual = float(np.linalg.norm(residual[self.free])/max(np.linalg.norm(self.force[self.free]), 1.e-20))
        self.reaction_force = [float(residual[np.intersect1d(self.fixed, dofs)].sum()) for dofs in self.basis.nodal_dofs]
        return self.observed

    def jacobian(self, raw, decode, step=2.e-5):
        self.solve(decode(raw))
        right_hand_sides = []
        for index in range(len(raw)):
            delta = np.zeros_like(raw)
            delta[index] = step*max(1., abs(raw[index]))
            _, _, plus, force_plus, _ = self.assemble(decode(raw+delta))
            _, _, minus, force_minus, _ = self.assemble(decode(raw-delta))
            derivative = (force_plus-force_minus-(plus-minus)@self.displacement)/(2*delta[index])
            right_hand_sides.append(derivative[self.free])
        tangents = self.factor.solve(np.column_stack(right_hand_sides))
        return np.asarray(self.operator[:, self.free]@tangents)
