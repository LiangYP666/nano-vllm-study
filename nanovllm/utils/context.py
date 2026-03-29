from dataclasses import dataclass
import torch


"""
Prefill 和 Decode 两个阶段需要的元信息不同。我们用一个 Context 数据结构来统一管理

Context 是一个全局单例，通过 set_context / get_context / reset_context 来操作

为什么用全局变量？因为 Context 需要被模型的各个层访问（主要是 Attention 层），
而模型的 forward 签名是固定的 (input_ids, positions)。
用全局变量可以在不改变模型接口的情况下传递额外信息。
"""

@dataclass
class Context:
    is_prefill: bool = False   # 当前是否处于预填充（prefill）阶段，处理输入提示（prompt）的阶段
    cu_seqlens_q: torch.Tensor | None = None   # Query 累计长度
    cu_seqlens_k: torch.Tensor | None = None   # Key 累计长度 
    max_seqlen_q: int = 0                      # 最长 Query 长度
    max_seqlen_k: int = 0                      # 最长 Key 长度
    slot_mapping: torch.Tensor | None = None   # KV缓存中的槽位映射，将逻辑位置映射到物理缓存位置
    context_lens: torch.Tensor | None = None   # 每个序列的上下文长度（Decode 用）
    block_tables: torch.Tensor | None = None   # 物理块表

_CONTEXT = Context()   # 创建一个全局的Context实例_CONTEXT，作为默认上下文对象。

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()


"""
这个文件实现了一个全局上下文管理机制，主要用于在LLM推理过程中传递和管理与注意力计算相关的各种参数和状态信息。
这种设计模式允许在不显式传递大量参数的情况下，在不同模块之间共享上下文信息。
"""
