"""Geometry-dependent neural trace field. Statically condense its elastic lift."""
import numpy as np
from scipy import sparse, linalg
from scipy.sparse.linalg import splu
from scipy.optimize import linprog
from neural_field import local_coords


def radius_offset(xy,theta):
    x,y=local_coords(xy,theta)
    radius=np.maximum(np.hypot(x,y),1.e-10)
    return (radius-1)*np.hypot(*(xy-theta[:2]).T)/radius


class NeuralTrace:
    def __init__(self,grid,prior,theta,sensors,band=.008,multiscale=False):
        self.grid=grid
        offset=radius_offset(grid.cent,theta)
        uncertain=np.flatnonzero(np.abs(offset)<=band)
        self.xy=grid.cent[uncertain]
        self.outer_xy=grid.cent[np.abs(offset)>band]
        self.outer_keep=offset[np.abs(offset)>band]>0
        self.anchor=theta
        self.band=band
        shell=offset<max(.048,3*band)
        outer_nodes=np.unique(grid.tri[~shell])
        inner_nodes=np.unique(grid.tri[shell])
        port=np.intersect1d(inner_nodes,outer_nodes)
        port=port[grid.xy[port,0]>-.5]
        gport=grid.xy[port]
        if prior is not None:
            # Refit only the readout of the pretrained mixed-field network on
            # the trace. SVD removes numerically dependent coordinate features.
            feats=prior.hidden(theta,gport).double().numpy()
            feats=np.column_stack([feats,gport[:,0]+.5])
        else:
            # Same port rank, geometry-aware Fourier basis for the ablation.
            dx,dy=(gport-theta[:2]).T
            phase=np.arctan2(dy,dx)
            rad=np.hypot(dx,dy)
            phase=phase[:,None]*np.arange(1,17)
            trig=np.column_stack([np.ones(len(port)),np.sin(phase),np.cos(phase)])
            feats=np.column_stack([trig,rad[:,None]*trig])
        if multiscale and prior is not None:
            # Reuse the pretrained trunk at several coordinate scales. This
            # enriches the neural trace without an online FEM snapshot.
            center=theta[:2]
            views=[feats]
            for scale,turn in [(1.7,0.),(2.7,.55),(3.6,1.25)]:
                r=np.array([[np.cos(turn),-np.sin(turn)],[np.sin(turn),np.cos(turn)]])
                local=(gport-center)@r*scale
                views.append(prior.hidden(theta,local).double().numpy())
            feats=np.column_stack(views)
        elif multiscale:
            # Snapshot-free non-neural control. Add radial Fourier orders on
            # the same port and optimize with the identical inverse algorithm.
            envelope=(rad-rad.mean())/max(rad.std(),.01)
            feats=np.column_stack([trig*envelope[:,None]**k for k in range(4)])
        else:
            # One physics snapshot at the inferred anchor enriches both trial
            # spaces identically. No measured field or ground-truth geometry.
            K0=grid.solid-grid.assemble(offset<=0)
            free=(K0.diagonal()>1.e-8)&np.repeat(grid.xy[:,0]>-.5,2)
            u_anchor=np.zeros(len(free))
            u_anchor[free]=splu(K0[free][:,free].tocsc()).solve(grid.force[free])
            feats=np.column_stack([feats,u_anchor.reshape(-1,2)[port]/.003])
        U,s,_=np.linalg.svd(feats,full_matrices=False)
        modes=U[:,s>s[0]*1.e-6]
        if multiscale:
            modes=modes[:,:min(140,int(.8*len(port)))]
        self.rank=modes.shape[1]
        trace=sparse.kron(modes,sparse.eye(2),format="csr")
        var=np.unique(grid.dofs[uncertain])
        pdofs=(2*port[:,None]+[0,1]).ravel()
        self.var_n=len(var)
        self.nred=len(var)+trace.shape[1]
        dim=len(grid.force)
        basis=sparse.vstack([sparse.eye(len(var)),sparse.csr_matrix((len(pdofs),len(var)))])
        nodal=sparse.hstack([basis,sparse.vstack([sparse.csr_matrix((len(var),trace.shape[1])),trace])]).tocsr()
        ix=np.r_[var,pdofs]
        basis=sparse.coo_matrix(nodal)
        P=sparse.csr_matrix((basis.data,(ix[basis.row],basis.col)),shape=(dim,self.nred))
        K=grid.assemble(offset>=-band)
        active=(K.diagonal()>1.e-9)&np.repeat(grid.xy[:,0]>-.5,2)
        active[ix]=False
        stable=np.flatnonzero(active)
        self.u0=np.zeros(dim)
        self.lift=np.zeros((dim,self.nred))
        self.lift[ix]=nodal.toarray()
        self.S=(P.T@K@P).toarray()
        self.f=np.ravel(P.T@grid.force)
        kp=K@P
        # The fixed port separates far field and near-hole annulus. Only solve
        # the right hand sides that actually load each region.
        inside=np.isin(stable//2,inner_nodes)
        for dofs in (stable[inside],stable[~inside]):
            if not len(dofs):
                continue
            factor=splu(K[dofs][:,dofs].tocsc())
            coupling=kp[dofs].tocsc()
            cols=np.flatnonzero(np.diff(coupling.indptr))
            B=coupling[:,cols].toarray()
            lift=-factor.solve(B)
            particular=factor.solve(grid.force[dofs])
            self.lift[np.ix_(dofs,cols)]=lift
            self.u0[dofs]=particular
            self.S[np.ix_(cols,cols)]+=B.T@lift
            self.f[cols]-=B.T@particular
        self.S=(self.S+self.S.T)/2
        self.meas=self.lift[sensors]
        self.meas0=self.u0[sensors]
        dofs=np.searchsorted(var,grid.dofs[uncertain])
        self.rows=np.repeat(dofs,6,axis=1)
        self.cols=np.tile(dofs,(1,6))
        self.dofs=dofs
        self.element_type=uncertain//grid.n**2
        self.values=np.asarray(grid.ke)[self.element_type].reshape(-1,36)
        self.factors=[]
        for ke in grid.ke:
            ev,v=np.linalg.eigh(ke)
            self.factors.append((np.sqrt(ev[-3:])*v[:,-3:]).T)
        self.cache={}
        self.calls=0

    def mask(self,theta):
        x,y=local_coords(self.xy,theta)
        return x*x+y*y <= 1

    def valid(self,theta):
        x,y=local_coords(self.outer_xy,theta)
        return np.array_equal(x*x+y*y>1,self.outer_keep)

    def matrix(self,mask):
        K=self.S.copy()
        np.add.at(K,(self.rows[mask],self.cols[mask]),-self.values[mask])
        return K

    def solve(self,mask):
        K=self.matrix(mask)
        valid=np.diag(K)>1.e-8
        w=np.zeros(len(K))
        a=K[np.ix_(valid,valid)]
        w[valid]=linalg.cho_solve(linalg.cho_factor(a,check_finite=False),self.f[valid],check_finite=False)
        self.calls+=1
        return w

    def flip_responses(self,mask,selected):
        # Each single triangle changes the stiffness by rank three. Woodbury
        # evaluates all trial boundary responses with one factorization.
        K=self.matrix(mask)
        K.flat[::len(K)+1]+=1.e-7
        factor=linalg.cho_factor(K,check_finite=False)
        w=linalg.cho_solve(factor,self.f,check_finite=False)
        H=linalg.cho_solve(factor,np.eye(len(K)),check_finite=False)
        adj=self.meas@H
        idx=self.dofs[selected]
        B=np.asarray(self.factors)[self.element_type[selected]]
        HB=H[idx[:,:,None],idx[:,None,:]]@B.transpose(0,2,1)
        sign=np.where(mask[selected],1.,-1.)
        middle=np.eye(3)+sign[:,None,None]*(B@HB)
        amp=np.linalg.solve(middle,B@w[idx][...,None])
        obs=np.einsum("mni,nij,njk->nm",adj[:,idx],B.transpose(0,2,1),amp)
        return -sign[:,None]*obs

    def observe(self,mask):
        key=np.packbits(mask).tobytes()
        if key not in self.cache:
            self.cache[key]=self.meas0+self.meas@self.solve(mask)
        return self.cache[key]

    def field(self,theta):
        return (self.u0+self.lift@self.solve(self.mask(theta))).reshape(-1,2)


def conic(theta,origin):
    a,b,g=theta[2:]
    c,s=np.cos(np.deg2rad(g)),np.sin(np.deg2rad(g))
    R=np.array([[c,-s],[s,c]])
    Q=(R/np.array([a*a,b*b]))@R.T
    d=theta[:2]-origin
    scale=1-d@Q@d
    return np.r_[Q[0,0],2*Q[0,1],Q[1,1],-2*Q@d]/scale


def from_conic(q,origin):
    Q=np.array([[q[0],q[1]/2],[q[1]/2,q[2]]])
    d=np.linalg.solve(Q,-q[3:]/2)
    eig,V=np.linalg.eigh(Q)
    axes=np.sqrt((1+d@Q@d)/eig)
    return np.r_[origin+d,axes,np.rad2deg(np.arctan2(V[1,0],V[0,0]))%180]


def conic_features(xy,origin):
    x,y=(xy-origin).T
    return np.column_stack([x*x,x*y,y*y,x,y])


def feasible_center(chart,mask):
    # All ellipses in this classification cell yield the same discrete hole.
    # Return an interior representative rather than an arbitrary mesh threshold.
    X=conic_features(chart.xy,chart.anchor[:2])
    signs=np.where(mask,1.,-1.)
    D=signs[:,None]*X
    sol=linprog([0,0,0,0,0,-1],A_ub=np.column_stack([D,np.ones(len(D))]),b_ub=signs,
                bounds=[(None,None)]*6,method="highs")
    if sol.success and sol.x[-1]>1.e-10:
        cand=from_conic(sol.x[:5],chart.anchor[:2])
        if chart.valid(cand) and np.array_equal(chart.mask(cand),mask):
            return cand
    return None


def central_ellipse(chart,theta):
    cand=feasible_center(chart,chart.mask(theta))
    return theta if cand is None else cand
