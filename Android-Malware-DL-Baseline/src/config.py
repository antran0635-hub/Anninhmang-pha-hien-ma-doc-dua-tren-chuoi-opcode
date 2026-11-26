from dataclasses import dataclass
@dataclass
class Config:
    embedding_dim: int = 128
    hidden_dim: int = 128
    lstm_layers: int = 2
    lstm_dropout: float = 0.3
    transformer_layers: int = 2
    transformer_heads: int = 4
    transformer_ff: int = 256
    transformer_dropout: float = 0.1
    batch_size: int = 64
    learning_rate: float = 1e-3
    epochs: int = 15
    patience: int = 4
    seed: int = 42
PAD_ID = 0
