"""Angle-free symmetric semiaxis tensor; no eigenvectors in training."""
import torch


def shape(raw,mode,polar_decode):
    if mode=='polar_matched':
        theta=polar_decode(raw)
        a,b,g=theta[2],theta[3],theta[4]
        c,s=g.cos(),g.sin()
        S=torch.stack([torch.stack([a*c*c+b*s*s,(a-b)*c*s]),
                       torch.stack([(a-b)*c*s,a*s*s+b*c*c])])
        return theta[:2],S,torch.zeros_like(raw[0],dtype=torch.bool)
    center=-.25+.5*raw[:2].sigmoid()
    m=.25+.0625*raw[2]
    d1,d2=.0625*raw[3],.0625*raw[4]
    # Projection preserves the original physical ellipse set after axis-swap
    # equivalence: major in [.08,.42], minor in [.05,.30]. It is inactive near
    # the starting circle and target. Epsilon avoids a singular inactive branch.
    r=(d1*d1+d2*d2+1.e-24).sqrt()
    major,minor=m+r,m-r
    active=(major<.08)|(major>.42)|(minor<.05)|(minor>.30)
    a,b=major.clamp(.08,.42),minor.clamp(.05,.30)
    near_circle=r<1.e-9
    projected_mean=torch.where(near_circle,m.clamp(.08,.30),(a+b)/2)
    projected_factor=torch.where(near_circle,torch.ones_like(r),(a-b)/(2*r))
    mean=torch.where(active,projected_mean,m)
    factor=torch.where(active,projected_factor,torch.ones_like(r))
    x,y=d1*factor,d2*factor
    S=torch.stack([torch.stack([mean+x,y]),torch.stack([y,mean-x])])
    return center,S,active


def inverse2(S):
    det=S[0,0]*S[1,1]-S[0,1]*S[1,0]
    return torch.stack([torch.stack([S[1,1],-S[0,1]]),torch.stack([-S[1,0],S[0,0]])])/det


def decode(raw,mode,polar_decode):
    if mode=='polar_matched': return polar_decode(raw)
    center,S,_=shape(raw,mode,polar_decode)
    m=(S[0,0]+S[1,1])/2
    d1,d2=(S[0,0]-S[1,1])/2,S[0,1]
    r=torch.hypot(d1,d2)
    # Only reporting/checkpoint export uses angle conversion, never the loss.
    angle=.5*torch.atan2(d2,d1)
    return torch.cat([center,torch.stack([m+r,m-r,angle])])


def samples(raw,mode,polar_decode,base,phi):
    center,S,active=shape(raw,mode,polar_decode)
    inv=inverse2(S)
    angles=2*torch.pi*base[:,:1]
    direction=torch.cat([angles.cos(),angles.sin()],dim=1)
    inner=((direction@inv).square().sum(dim=1,keepdim=True)+1.e-18).rsqrt()+.0001
    dx,dy=direction[:,:1],direction[:,1:]
    tx=torch.where(dx>0,(.5-center[0])/dx.clamp_min(1.e-12),(-.5-center[0])/dx.clamp_max(-1.e-12))
    ty=torch.where(dy>0,(.5-center[1])/dy.clamp_min(1.e-12),(-.5-center[1])/dy.clamp_max(-1.e-12))
    outer=torch.minimum(tx,ty)
    radius=(inner.square()+base[:,1:]*(outer.square()-inner.square()).clamp_min(1.e-10)).sqrt()
    interior=center+radius*direction
    e=torch.cat([phi.cos(),phi.sin()],dim=1)
    hole=center+e@S
    normal=-e@inv
    normal=normal/normal.square().sum(dim=1,keepdim=True).sqrt()
    return interior,hole,normal,active
