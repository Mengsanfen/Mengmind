from transformers import PretrainedConfig

class MengMindConfig(PretrainedConfig):
    model_type = "mengmind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = 0,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        ############ MoE ############
        use_moe: bool = False,
        num_experts_per_tok: int = 2,
        n_routed_experts: int = 4,
        n_shared_experts: int = 1,
        scoring_func: str = "softmax",
        aux_loss_alpha: float = 0.01,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.scoring_func = scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )


import torch
import torch.nn as nn
import math
from typing import Optional, Tuple, Union
from torch.nn import functional as F
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

# 继承nn.Module类
class RMSNorm(nn.Module):
# __init__初始化
    def __init__(self, dim:int, eps:float=1e-5):
        super().__init__()
        self.dim=dim
        self.eps=eps
        self.weight=nn.Parameter(torch.ones(dim))

# _norm
    def _norm(self, x):
        return x * torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

# forward
    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)
    
# def precompute_freqs_cis(dim:int, end:int(32*1024), rope_base, rop_scaling:Optional[dict]=None):
    # 初始化RoPE频率
    # pass


def repeat_kv(x:torch.Tensor, n_repeats:int) -> torch.Tensor:
    # 重复kv
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_repeats == 1:
        return x
    
    return (
        x
        .unsqueeze(3)
        .expand(bs, slen, num_key_value_heads, n_repeats, head_dim)
        .reshape(bs, slen, num_key_value_heads * n_repeats, head_dim)
    )

class Attention(nn.Module):
    def __init__(self, args:MengMindConfig):
        super().__init__()

        self.num_key_value_heads = args.num_attention_heads if args.num_key_value_heads is None else args.num_key_value_heads
        # 保证Q是KV的倍数
        assert args.num_attention_heads % args.num_key_value_heads == 0, f"num_attention_heads {args.num_attention_heads} must be divisible by num_key_value_heads {args.num_key_value_heads}"

        self.n_local_heads = args.num_attention_heads
        self.num_key_value_heads = args.num_key_value_heads
        self.n_rep = self.n_local_heads // self.num_key_value_heads
        self.head_dim = args.hidden_size // args.num_attention_heads

        self.q_proj = nn.Linear(args.hidden_size, args.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(args.num_attention_heads * self.head_dim, args.hidden_size, bias=False)

        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout

        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and args.flash_attention

    def forward(
            self, 
            x:torch.Tensor, 
            position_embedding:Tuple[torch.Tensor, torch.Tensor], 
            past_key_value:Optional[Tuple[torch.Tensor, torch.Tensor]] = None, 
            use_cache=False, 
            attention_mask:Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # 投影，计算q,k,v
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # 把输入拆分成多个头，用view
        q = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim )
        k = xk.view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        v = xv.view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        # q和k,使用roPE
        
        # 对于k和v，使用repeat(注意 kv cache)
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None

        xq, xk, xv = (
            xq.transpose(1, 2),
            # [bsz, n_local_heads, seq_len, head_dim]
            repeat_kv(xk, self.n_rep).transpose(1, 2),
            repeat_kv(xv, self.n_rep).transpose(1, 2),
        )
        # 进行attention计算，q@k.T/sqrt(dk)
        if self.flash and seq_len > 1 and (attention_mask is None or torch.all(attention_mask == 1)):
            attn_mask = (
                None
                if attention_mask is None
                else 
                attention_mask.view(bsz, 1, 1, -1)
                .expand(bsz, self.n_local_heads, seq_len, -1).bool()
            )
            output = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=attn_mask, dropout_p=self.dropout
                                                    if self.training else 0.0, is_causal=True)
        else:
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + torch.triu(
                torch.full((seq_len, seq_len), float('-inf'), device=scores.device),
                diagonal=1
            ).unsqueeze(0).unsqueeze(0)
        # 最后拼接头，输出投影，返回

            if attention_mask is not None:
                extended_attention_mask = attention_mask[:, None, None, :]
                extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
                scores = scores + extended_attention_mask

            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            scores = self.attn_dropout(scores)
            output = scores @ xv
        
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.out_proj(output))
        return output, past_kv

class FeedForward(nn.Module):
    # 初始化
    # 升维
    # 降维
    # 门控
    # dropout
    # 激活函数
    def __init__(self, args:MengMindConfig):
        super().__init__()
        if args.intermediate_size is None:
            intermediate_size = int(args.hidden_size * 8 / 3)
            args.intermediate_size = 64 * ((intermediate_size + 63) // 64) * 64

        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.dropout = nn.Dropout(args.dropout)
        self.act_fn = ACT2FN[args.hidden_act]

    def forward(self, x):
        return self.dropout(
            self.down_proj(self.up_proj(x) * self.act_fn(self.gate_proj(x)))
            )

class MengMindBlock(nn.Module):
    def __init__(self, layer_id:int, config:MengMindConfig):
        super().__init__()
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.self_attn = Attention(config)

        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config)

    def forward(self, hidden_status, position_embeddings, past_key_value=None, attention_mask=None, use_cache=False):
        residual = hidden_status
        hidden_status = self.input_layernorm(hidden_status)
        hidden_status, present_key_value = self.self_attn(
            self.input_layernorm(hidden_status), position_embeddings, past_key_value=past_key_value, attention_mask=attention_mask, use_cache=use_cache
        )
        hidden_status = residual + hidden_status
        hidden_status = self.mlp(self.post_attention_layernorm(hidden_status)) + hidden_status
        return hidden_status, present_key_value
    
class MengMindModel(nn.Module):

    def __init__(self, config:MengMindConfig):
        super().__init__()
        self.vocab_size, self.num_hidden_layers = (
            config.vocab_size,
            config.num_hidden_layers,
        )

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        self.dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList(
            [MengMindBlock(i, config) for i in range(self.num_hidden_layers)]
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # RoPE预计算


        # self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        # self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(
            self,
            input_ids:Optional[torch.Tensor]=None,
            attention_mask:Optional[torch.Tensor]=None,
            past_key_values:Optional[Tuple[Tuple[torch.Tensor]]]=None,
            use_cache:Optional[bool]=None,
            **kwargs,
    ):
        assert input_ids is not None, "input_ids cannot be None"
        batch_size, seq_len = input_ids.shape

        if hasattr(past_key_values, "layers"):
            past_key_values = None

        # past_key_values = past_key_values or [None] * len(self.layers)

        hidden_status = self.dropout(self)

        position_embeddings = self.embed_tokens(input_ids)

        presents = () if use_cache else None

        for i, (layer_module) in enumerate(self.layers):
            layer_past = past_key_values[i] if past_key_values is not None else None
            hidden_status, present = layer_module(
                hidden_status,
                position_embeddings,
                layer_past,
                attention_mask,
                use_cache,
            )
        hidden_status = self.norm(hidden_status)

        return hidden_status, presents
    
class MengMindForCasualLM(PreTrainedModel, GenerationMixin):
    config_class = MengMindConfig
    
    def __init__(self, config:MengMindConfig):
        self.config = config
        super().__init__(config)

        self.model = MengMindModel(config)

        self.lm_head = nn.Linear(
            self.config.hidden_size, self.config.vocab_size, bias=False
        )

        # 权重共享
        # 输出层的权重和嵌入层的权重共享
        self.model.embed_tokens.weight = self.lm_head.weight

    
    def forward(self, input_ids:Optional[torch.Tensor]=None, attention_mask:Optional[torch.Tensor]=None, past_key_values:Optional[Tuple[Tuple[torch.Tensor]]]=None,
                use_cache:Optional[bool]=None, logits_to_keep:Union[int, torch.Tensor]=0, **args):
        hidden_status, past_key_values = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args
        )
        # 如果logits_to_keep是整数，那就保留最后N个整数
        # 生成的时候只需要保留最后的logits来预测下一个token
        slice_indices = (slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep)
        logits = self.lm_head(hidden_status[..., slice_indices, :])

        return CausalLMOutputWithPast(
            logits=logits,
            # past_key_values=past_key_values,
            hidden_states=hidden_status
        )