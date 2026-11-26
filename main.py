import argparse,json
from pathlib import Path
import pandas as pd, torch
from src.config import Config
from src.dataset import load_data,loaders
from src.lstm_model import BiLSTMClassifier
from src.transformer_model import TransformerClassifier
from src.train import seed_all,run_model

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input-dir',default='data/output/dl'); p.add_argument('--output-dir',default='.'); p.add_argument('--epochs',type=int,default=15); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--learning-rate',type=float,default=1e-3); p.add_argument('--patience',type=int,default=4); a=p.parse_args()
    c=Config(epochs=a.epochs,batch_size=a.batch_size,learning_rate=a.learning_rate,patience=a.patience); seed_all(c.seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device)
    data,vocab,seq_cfg,vocab_size=load_data(a.input_dir); print('Vocabulary size:',vocab_size)
    for s,(x,y) in data.items(): print(s,x.shape,'labels:',{int(k):int(v) for k,v in zip(*__import__('numpy').unique(y,return_counts=True))})
    dl=loaders(data,c.batch_size)
    models={'BiLSTM':BiLSTMClassifier(vocab_size,c.embedding_dim,c.hidden_dim,c.lstm_layers,c.lstm_dropout), 'Transformer':TransformerClassifier(vocab_size,c.embedding_dim,c.transformer_heads,c.transformer_layers,c.transformer_ff,c.transformer_dropout)}
    rows=[]; histories={}
    for name,model in models.items():
        m,h=run_model(name,model,dl,device,a.output_dir,c.epochs,c.learning_rate,c.patience); rows.append(m); histories[name]=h
    r=Path(a.output_dir)/'results'; r.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(r/'model_comparison.csv',index=False); (r/'training_history.json').write_text(json.dumps(histories,indent=2),encoding='utf-8'); (r/'test_metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8'); print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__': main()
