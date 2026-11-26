import copy, random, time
import numpy as np, torch
from torch import nn
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
@torch.no_grad()
def predict(model,loader,device):
    model.eval(); ys=[]; ps=[]; start=time.perf_counter()
    for x,y in loader:
        p=torch.sigmoid(model(x.to(device))).cpu().numpy(); ps.extend(p); ys.extend(y.numpy())
    return np.asarray(ys,dtype=int),np.asarray(ps),time.perf_counter()-start

def metrics(y,p):
    pred=(p>=0.5).astype(int)
    return {'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist()}

def run_model(name,model,loaders,device,out,epochs,lr,patience):
    from pathlib import Path
    out=Path(out); (out/'models').mkdir(parents=True,exist_ok=True); (out/'results/figures').mkdir(parents=True,exist_ok=True)
    model.to(device); loss_fn=nn.BCEWithLogitsLoss(); opt=torch.optim.Adam(model.parameters(),lr=lr)
    best=-1; best_state=None; wait=0; hist={'train_loss':[],'val_loss':[],'val_f1':[]}; t0=time.perf_counter()
    for ep in range(epochs):
        model.train(); total=0; count=0
        for x,y in loaders['train']:
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True); loss=loss_fn(model(x),y); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=loss.item()*len(y); count+=len(y)
        train_loss=total/max(count,1); vy,vp,_=predict(model,loaders['validation'],device); vm=metrics(vy,vp)
        model.eval(); vt=0; vc=0
        with torch.no_grad():
            for x,y in loaders['validation']:
                x=x.to(device); y=y.to(device); l=loss_fn(model(x),y); vt+=l.item()*len(y); vc+=len(y)
        val_loss=vt/max(vc,1); hist['train_loss'].append(train_loss); hist['val_loss'].append(val_loss); hist['val_f1'].append(vm['f1'])
        print(f'{name} epoch {ep+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_f1={vm["f1"]:.4f}')
        if vm['f1']>best:
            best=vm['f1']; best_state=copy.deepcopy(model.state_dict()); torch.save({'model_state_dict':best_state,'best_validation_f1':best},out/f'models/{name.lower()}_best.pt'); wait=0
        else:
            wait+=1
            if wait>=patience: print('Early stopping'); break
    train_seconds=time.perf_counter()-t0
    if best_state is None: raise RuntimeError(f'{name}: checkpoint not created')
    model.load_state_dict(best_state); y,p,infer_seconds=predict(model,loaders['test'],device); m=metrics(y,p); cm=np.array(m.pop('confusion_matrix'))
    fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm); ax.set(title=f'{name} confusion matrix',xlabel='Predicted',ylabel='Actual',xticks=[0,1],yticks=[0,1]); ax.set_xticklabels(['benign','malware']); ax.set_yticklabels(['benign','malware'])
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.tight_layout(); fig.savefig(out/f'results/figures/{name.lower()}_confusion_matrix.png',dpi=160); plt.close(fig)
    m.update({'model':name,'train_seconds':train_seconds,'test_inference_seconds':infer_seconds,'best_validation_f1':best,'epochs_trained':len(hist['train_loss'])})
    return m,hist
