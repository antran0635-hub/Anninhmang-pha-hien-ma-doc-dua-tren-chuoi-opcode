import math, torch
from torch import nn
class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=20000):
        super().__init__(); pos=torch.arange(max_len).float().unsqueeze(1); div=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model)); pe=torch.zeros(max_len,d_model)
        pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div[:pe[:,1::2].shape[1]])
        self.register_buffer('pe',pe.unsqueeze(0))
    def forward(self,x):
        if x.size(1)>self.pe.size(1): raise ValueError('Sequence exceeds positional encoding max_len')
        return x+self.pe[:,:x.size(1)]
class TransformerClassifier(nn.Module):
    def __init__(self,vocab_size,embedding_dim=128,num_heads=4,num_layers=2,ff_dim=256,dropout=0.1,pad_id=0):
        super().__init__()
        if embedding_dim%num_heads: raise ValueError('embedding_dim must be divisible by num_heads')
        self.pad_id=pad_id; self.embedding=nn.Embedding(vocab_size,embedding_dim,padding_idx=pad_id); self.pos=PositionalEncoding(embedding_dim)
        layer=nn.TransformerEncoderLayer(d_model=embedding_dim,nhead=num_heads,dim_feedforward=ff_dim,dropout=dropout,batch_first=True,norm_first=True,activation='gelu')
        self.encoder=nn.TransformerEncoder(layer,num_layers); self.norm=nn.LayerNorm(embedding_dim); self.drop=nn.Dropout(dropout); self.fc=nn.Linear(embedding_dim,1)
    def forward(self,x):
        mask=x.eq(self.pad_id); z=self.pos(self.embedding(x)*math.sqrt(self.embedding.embedding_dim)); z=self.norm(self.encoder(z,src_key_padding_mask=mask))
        valid=(~mask).unsqueeze(-1).to(z.dtype); pooled=(z*valid).sum(1)/valid.sum(1).clamp(min=1)
        return self.fc(self.drop(pooled)).squeeze(1)
