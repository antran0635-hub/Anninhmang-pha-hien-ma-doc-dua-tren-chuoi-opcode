import torch
from src.lstm_model import BiLSTMClassifier
from src.transformer_model import TransformerClassifier

def test_bilstm_output_shape():
    m=BiLSTMClassifier(40,embedding_dim=16,hidden_dim=8,num_layers=1); x=torch.tensor([[3,4,0],[5,6,7]]); assert m(x).shape==(2,)
def test_transformer_output_shape():
    m=TransformerClassifier(40,embedding_dim=16,num_heads=4,num_layers=1,ff_dim=32); x=torch.tensor([[3,4,0],[5,6,7]]); assert m(x).shape==(2,)
def test_invalid_attention_heads():
    try: TransformerClassifier(40,embedding_dim=15,num_heads=4)
    except ValueError: return
    assert False, 'Expected ValueError'
