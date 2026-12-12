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
    