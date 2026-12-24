"""
    Configuration for the ergo model 
    
"""

class config:
    vocab_size: int = 262144
    
    # Attention config 
    num_attention_head: int = 64
    
    # Mixture of experts config
    num_experts: int = 256
    num_experts_per_token: int = 8
    moe_routing_method: str = "sigmoid_topk"
    
    
    # feed forward network config 
    hidden_size: int = 8192
    first_dense_intermediate_size: int = 32768
    intermediate_size: int = 4096

    # dropout config
    dropout: float = 0.1  # chance of zeroing each value during training; 0.0 turns it off