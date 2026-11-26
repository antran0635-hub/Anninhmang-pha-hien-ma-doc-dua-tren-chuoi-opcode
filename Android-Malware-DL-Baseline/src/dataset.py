import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

FILES = [f'{p}_{s}_dl.npy' for s in ('train','validation','test') for p in ('X','y')]
class OpcodeDataset(Dataset):
    def __init__(self, X, y):
        self.X=torch.as_tensor(X,dtype=torch.long); self.y=torch.as_tensor(y,dtype=torch.float32).reshape(-1)
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.X[i],self.y[i]

def load_data(folder):
    folder=Path(folder); missing=[x for x in FILES if not (folder/x).exists()]
    if missing: raise FileNotFoundError(f'Thiếu file trong {folder}: {missing}. Hãy lấy từ data/output/dl/ của pipeline nhóm.')
    data={}
    for s in ('train','validation','test'):
        X=np.load(folder/f'X_{s}_dl.npy',allow_pickle=False); y=np.load(folder/f'y_{s}_dl.npy',allow_pickle=False).reshape(-1)
        if X.ndim!=2 or not np.issubdtype(X.dtype,np.integer): raise ValueError(f'X_{s} phải là ma trận ID nguyên 2 chiều; nhận {X.shape}/{X.dtype}')
        if len(X)!=len(y): raise ValueError(f'X/y sample count mismatch: {s}')
        if not np.isin(y,[0,1]).all(): raise ValueError(f'Nhãn {s} phải chỉ gồm 0 và 1')
        data[s]=(X.astype('int64',copy=False),y.astype('float32',copy=False))
    if len({v[0].shape[1] for v in data.values()})!=1: raise ValueError('Độ dài chuỗi giữa các split không đồng nhất')
    vp=folder/'vocabulary.json'; cp=folder/'sequence_config.json'
    if not vp.exists() or not cp.exists(): raise FileNotFoundError('Cần vocabulary.json và sequence_config.json')
    vocab=json.loads(vp.read_text(encoding='utf-8')); config=json.loads(cp.read_text(encoding='utf-8'))
    # Contract from group pipeline: PAD=0. Infer embedding size from maximum ID actually present.
    vocab_size=max(int(X.max()) for X,_ in data.values())+1
    return data,vocab,config,vocab_size

def loaders(data,batch_size):
    return {s:DataLoader(OpcodeDataset(X,y),batch_size=batch_size,shuffle=(s=='train')) for s,(X,y) in data.items()}
