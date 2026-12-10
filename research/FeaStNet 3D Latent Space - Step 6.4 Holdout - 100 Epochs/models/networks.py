"""FeaStNet encoder and lipid-ID conditioned graph displacement decoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from .conv import FeaStConv


class FeaStNet(nn.Module):
    def __init__(self,reference,heads=4):
        super().__init__()
        self.fc0=nn.Linear(5,16)
        self.conv1=FeaStConv(16,32,heads=heads)
        self.conv2=FeaStConv(32,64,heads=heads)
        self.conv3=FeaStConv(64,128,heads=heads)
        self.fc1=nn.Linear(128,128)
        self.fc_z=nn.Linear(128,3)
        self.register_buffer('reference_xyz',torch.as_tensor(reference).clone())
        self.node_embedding=nn.Embedding(len(reference),8)
        self.decoder_fc0=nn.Linear(16,32)
        self.decoder_conv1=FeaStConv(35,48,heads=heads)
        self.decoder_conv2=FeaStConv(51,32,heads=heads)
        self.decoder_out=nn.Linear(35,3)
        nn.init.normal_(self.decoder_out.weight,mean=0.,std=1e-3)
        nn.init.zeros_(self.decoder_out.bias)

    def encode(self,data):
        x=F.elu(self.fc0(data.x))
        x=F.elu(self.conv1(x,data.edge_index))
        x=F.elu(self.conv2(x,data.edge_index))
        x=F.elu(self.conv3(x,data.edge_index))
        pooled=global_mean_pool(x,data.batch,size=len(data.y))
        return self.fc_z(F.elu(self.fc1(pooled)))

    def decode(self,z,data):
        code=z[data.batch]
        reference=self.reference_xyz[data.node_id]
        identity=self.node_embedding(data.node_id)
        flags=torch.stack((data.side,data.rim),dim=1).float()
        x=F.elu(self.decoder_fc0(torch.cat((identity,reference,flags,code),dim=1)))
        x=F.elu(self.decoder_conv1(torch.cat((x,code),dim=1),data.edge_index))
        x=F.elu(self.decoder_conv2(torch.cat((x,code),dim=1),data.edge_index))
        return reference+self.decoder_out(torch.cat((x,code),dim=1))

    def forward(self,data,reconstruct=True):
        z=self.encode(data)
        return z,self.decode(z,data) if reconstruct else None


