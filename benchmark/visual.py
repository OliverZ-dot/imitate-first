"""Apply the public LeWM transforms on CPU, as in the upstream policy. Encode B=1."""

from torchvision.transforms import v2 as T
import torch
import numpy as np

tr = T.Compose(
    [
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        T.Resize(224),
    ]
)


def exact(net, x, dev):
    images = torch.stack([tr(i) for i in x.reshape((-1, 224, 224, 3))]).to(dev)

    def one(t):
        return net.projector(net.encoder(t, interpolate_pos_encoding=True).last_hidden_state[:, 0])

    return torch.cat([one(t) for t in images.split(1)]).reshape(len(x), 2, 192)
