import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
class BiLSTMClassifier(nn.Module):
    def __init__(self,vocab_size,embedding_dim=128,hidden_dim=128,num_layers=2,dropout=0.3,pad_id=0):
        super().__init__(); self.pad_id=pad_id
        self.embedding=nn.Embedding(vocab_size,embedding_dim,padding_idx=pad_id)
        self.lstm=nn.LSTM(embedding_dim,hidden_dim,num_layers=num_layers,batch_first=True,bidirectional=True,dropout=dropout if num_layers>1 else 0)
        self.drop=nn.Dropout(dropout); self.fc=nn.Linear(hidden_dim*2,1)
    def forward(self,x):
        lengths=x.ne(self.pad_id).sum(1).clamp(min=1).cpu(); z=self.embedding(x)
        packed=pack_padded_sequence(z,lengths,batch_first=True,enforce_sorted=False)
        _,(h,_)=self.lstm(packed)
        return self.fc(self.drop(torch.cat((h[-2],h[-1]),dim=1))).squeeze(1)
