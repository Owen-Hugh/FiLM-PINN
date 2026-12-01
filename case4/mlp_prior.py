"""Full-field concat MLP comparator, trained on the archived 400 geometries."""
import csv
import json
from time import perf_counter
import numpy as np
import torch
from torch import nn
from neural_field import DATA,ROOT


def condition(t):
    x,y,a,b,g=t
    return [x/.2,y/.2,(a-.30)/.12,(b-.155)/.095,np.sin(np.deg2rad(g)),np.cos(np.deg2rad(g))]


class ConcatNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList(nn.Linear(8 if i==0 else 64,64) for i in range(5))
        self.out=nn.Linear(64,2)

    def hidden_features(self,x):
        h=x
        for layer in self.layers:
            h=torch.tanh(layer(h))
        return h

    def forward(self,x):
        return (x[:,:1]+.5)*self.out(self.hidden_features(x))


class MLPPrior:
    def __init__(self):
        self.net=ConcatNet().eval()
        self.net.load_state_dict(torch.load(ROOT/"models/concat.pt",map_location="cpu"))

    def inputs(self,t,xy):
        return torch.from_numpy(np.column_stack([xy,np.broadcast_to(condition(t),(len(xy),6))]).astype("float32"))

    @torch.no_grad()
    def hidden(self,t,xy):
        x=self.inputs(t,xy)
        return (x[:,:1]+.5)*self.net.hidden_features(x)

    @torch.no_grad()
    def __call__(self,t,xy):
        return (.003*self.net(self.inputs(t,xy))).double().numpy()


def dataset(split,device):
    x,y=[],[]
    with (DATA/f"theta_{split}.csv").open() as f:
        for row in csv.DictReader(f):
            with np.load(DATA/"cache"/(row["theta_id"]+".npz")) as z:
                xy=z["data_xy"]
                x.append(np.column_stack([xy,np.broadcast_to(condition(z["theta"]),(len(xy),6))]))
                y.append(z["data_u_phys"]/.003)
    return tuple(torch.from_numpy(np.vstack(a).astype("float32")).to(device) for a in (x,y))


def train():
    start=perf_counter()
    torch.manual_seed(116)
    torch.set_num_threads(2)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=ConcatNet().to(device)
    x,y=dataset("train",device)
    vx,vy=dataset("val",device)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    best=np.inf
    history=[]
    dest=ROOT/"models"
    dest.mkdir(exist_ok=True)
    for step in range(1,8001):
        ids=torch.randint(len(x),(2048,),device=device)
        loss=(net(x[ids])-y[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (5500,7000):
            opt.param_groups[0]["lr"]*=.35
        if step%400==0:
            with torch.no_grad():
                error=float((net(vx)-vy).norm()/vy.norm())
            history.append([step,error])
            if error<best:
                best=error
                torch.save(net.state_dict(),dest/"concat.pt")
            print(step,error,flush=True)
    (dest/"concat_training.json").write_text(json.dumps(dict(device=device,steps=8000,
        seed=116,best_val_relative_l2=best,training_seconds=perf_counter()-start,validation_history=history),indent=2))


if __name__=="__main__":
    train()
