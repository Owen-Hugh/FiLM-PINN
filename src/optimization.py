import torch


class CapturedLoss:
    def __init__(self, model, problem):
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        problem.coords.requires_grad_(False)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                problem.loss(model)[0].backward()
        torch.cuda.current_stream().wait_stream(stream)
        model.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss, self.terms = problem.loss(model)
            self.loss.backward()
        self.gradients = [p.grad for p in self.parameters]

    def __call__(self):
        for p, grad in zip(self.parameters, self.gradients):
            p.grad = grad
        self.graph.replay()
        return self.loss


class CachedClosure:
    def __init__(self, parameters, closure):
        self.parameters, self.closure = list(parameters), closure
        self.point, self.value, self.gradients = None, None, None
        self.hits = 0

    def __call__(self):
        point = torch.cat([p.detach().reshape(-1) for p in self.parameters])
        if self.point is not None and torch.equal(point, self.point):
            for p, gradient in zip(self.parameters, self.gradients):
                p.grad = gradient
            self.hits += 1
            return self.value
        value = self.closure()
        self.point = point.clone()
        self.value = value.detach().clone()
        self.gradients = [p.grad.detach().clone() for p in self.parameters]
        return self.value
