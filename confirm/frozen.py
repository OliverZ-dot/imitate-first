"""Load the released local LeWM state dict strictly. Frozen readouts only."""
import argparse
import hashlib
import json
import numpy as np
import torch
from torch import nn
from revision.data import ROOT
from ti_jepa.vit_backbone import ViTTinyBackbone
from ti_jepa.official_predictor import ARPredictor, MLPHead, Embedder, OFFICIAL_PREDICTOR_KWARGS


class Frozen(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.encoder = ViTTinyBackbone().model
        self.encoder.config._attn_implementation = "eager"
        self.projector = MLPHead(192)
        self.pred_proj = MLPHead(192)
        self.action_encoder = Embedder(25 if name=="cube" else 10,10,192)
        self.predictor = ARPredictor(num_frames=3,input_dim=192,hidden_dim=192,output_dim=192,
                                     **OFFICIAL_PREDICTOR_KWARGS)
        path = ROOT.parent / "stable_worldmodel" / ("hf_"+name) / "weights.pt"
        self.checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        sd = torch.load(path,map_location="cpu",weights_only=True)
        rename = (("encoder.encoder.layer.", "encoder.layers."),
                  ("attention.attention.query.", "attention.q_proj."),
                  ("attention.attention.key.", "attention.k_proj."),
                  ("attention.attention.value.", "attention.v_proj."),
                  ("attention.output.dense.", "attention.o_proj."),
                  ("intermediate.dense.", "mlp.fc1."), ("output.dense.", "mlp.fc2."))
        if "encoder.layers.0.layernorm_before.weight" in self.state_dict():
            out = {}
            for k,v in sd.items():
                for old,new in rename:
                    k = k.replace(old,new)
                if k in out:
                    raise ValueError(k)
                out[k] = v
            sd = out
        self.load_state_dict(sd,strict=True)
        self.eval()

    def forward(self, x):
        mu = x.new_tensor([.485,.456,.406],dtype=torch.float32)
        std = x.new_tensor([.229,.224,.225],dtype=torch.float32)
        x = ((x.float()/255. - mu)/std).permute(0,3,1,2)
        if x.shape[-2:]!=(224,224):
            x=nn.functional.interpolate(x,(224,224),mode="bilinear",align_corners=False,antialias=True)
        return self.projector(self.encoder(x).last_hidden_state[:,0])


