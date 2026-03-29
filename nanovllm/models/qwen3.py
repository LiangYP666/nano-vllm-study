import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead


class Qwen3Attention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,   # 支持GQA（Grouped Query Attention），通过num_kv_heads < num_heads减少KV缓存内存
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: tuple | None = None,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim   # Q向量的总维度
        self.kv_size = self.num_kv_heads * self.head_dim   # K/V向量的总维度
        self.scaling = self.head_dim ** -0.5   # 缩放因子（1/sqrt(d_k)）
        self.qkv_bias = qkv_bias

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=None,   # Qwen3 模型 "rope_scaling": null，AutoConfig会设置rope_scaling为dict类型，get_rope 函数用@lru_cache(1) 装饰器缓存结果，lru_cache 要求所有参数都是可哈希的（hashable），但 rope_scaling 参数是字典类型，导致"unhashable type: 'dict'" 错误。
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)

        # 在 Attention 之前，QKV 投影的输出需要 reshape 成正确的形状
        # 这里 self.q_size = num_heads * head_dim，self.kv_size = num_kv_heads * head_dim
        # qkv [... , self.q_size + self.kv_size+ self.kv_size]
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)   # 重塑张量形状为[batch*seq_len, num_heads, head_dim]
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        
        if not self.qkv_bias:
            q = self.q_norm(q)
            k = self.k_norm(k)
        
        # 注意 RoPE 是在写入 KV Cache 之前应用的。所以缓存中存的是已经编码过位置信息的 K。
        # 这意味着同一个 token 在不同位置的 K 是不同的
        # 但这不影响 Prefix Cache 的正确性。因为 Prefix Cache 的哈希是基于 token 序列计算的，
        # 相同的 token 序列一定对应相同的位置，所以 K 值也一定相同。
        q, k = self.rotary_emb(positions, q, k)
        
        o = self.attn(q, k, v)
        output = self.o_proj(o.flatten(1, -1))
        return output


class Qwen3MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,   # 输入/输出维度
        intermediate_size: int,   # 中间层维度
        hidden_act: str,   # 激活函数类型
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(   # gate 和 up 合并成一个列并行层
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(   # down 是行并行层
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


class Qwen3DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # rms before Attention
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        
        # attention
        hidden_states = self.self_attn(positions, hidden_states)
        
        #  rms before MLP
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        
        # MLP
        hidden_states = self.mlp(hidden_states)
        
        return hidden_states, residual


class Qwen3Model(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states



"""
Qwen3ForCausalLM
  └── Qwen3Model
        ├── VocabParallelEmbedding
        ├── LayerList
        │     └── Qwen3DecoderLayer
        │           ├── RMSNorm (input)
        │           ├── Qwen3Attention
        │           ├── RMSNorm (post_attn)
        │           └── Qwen3MLP
        └── RMSNorm (final)
  └── ParallelLMHead

注意 forward 只返回 hidden_states，不返回 logits。compute_logits 是单独的方法。这是为了适应 ModelRunner 的两阶段设计：

Prefill/Eager 模式：调用 compute_logits(model(input_ids))
Graph 模式：先重放 graph 得到 hidden_states，再调用 compute_logits
为什么不把 LMHead 放入 Graph？

LMHead 的输出太大（Batch × VocabSize），显存占用高
Prefill 时只需要最后位置的 logits，这个 ga
"""
class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        
        # 很多模型（如 Qwen, Llama）的 Embedding 层和 LMHead 层共享权重。
        # 初始化时需要手动把数据指针指过去：这样两个模块共享同一块物理显存。
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        
        return self.lm_head(hidden_states)



"""
编译与性能
我们在关键的瓶颈位置用了 torch.compile：

RMSNorm：Element-wise 算子融合
SiluAndMul：激活函数融合
RotaryEmbedding：复杂的索引和三角函数计算
Sampler：Softmax + Argmax 融合
这些也是 PyTorch 2.0 推荐的优化点。对于矩阵乘法（Linear 层），cuBLAS 已经优化得很好，编译收益不大。


"""