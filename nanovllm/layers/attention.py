import torch
from torch import nn
import triton
import triton.language as tl   # tl 提供了 Triton 的内置函数和操作符

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache   # 处理变长序列的 FlashAttention, 支持 KV 缓存的 FlashAttention（用于解码阶段）
from nanovllm.utils.context import get_context

"""
Attention 层是推理框架的核心。它需要完成两件事：把当前计算的 KV 写入缓存，然后执行注意力计算。难点在于如何与分页的 KV Cache 高效配合。

slot_mapping 告诉我们每个 token 的 KV 应该写到物理缓存的哪个位置。这个写入操作用 Triton 实现。

实现了基于 Triton 和 FlashAttention 的注意力机制，支持预填充（prefill）和解码（decode）两个阶段，并包含 KV 缓存管理功能
"""

"""
key_ptr, value_ptr: 输入 key 和 value 张量的指针
key_stride, value_stride: key/value 张量在第一个维度的步长
k_cache_ptr, v_cache_ptr: KV 缓存的指针
slot_mapping_ptr: 槽位映射指针，指示每个 token 应该存储到缓存的哪个位置
D: tl.constexpr: 编译时常量，表示每个 token 的总维度（num_heads × head_dim)

"""
@triton.jit   # 将 Python 函数编译为 Triton GPU 内核
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    """
    这个内核每个 program 处理一个 token 的 KV 写入。D = num_kv_heads * head_dim 是每个 token 的 KV 向量长度。

    
    """
    idx = tl.program_id(0)   # 获取当前线程的 ID，每个线程处理一个 token
    
    slot = tl.load(slot_mapping_ptr + idx)   # 加载当前 token 对应的缓存槽位
    if slot == -1: return   # 如果 slot 为 -1，表示不需要存储到缓存（可能是填充 token），直接返回
    # 这是为了处理 CUDA Graph 的 padding。Graph 捕获时用的是固定大小的张量，实际 batch 可能更小，多余的位置 slot_mapping 填 -1，内核跳过这些位置。

    # key_stride行维度步长，每一行是一个token的K，维度是D = num_kv_heads * head_dim 
    key_offsets = idx * key_stride + tl.arange(0, D)   # 计算 key 和 value 张量中当前 token 的内存偏移量
    value_offsets = idx * value_stride + tl.arange(0, D)   # tl.arange(0, D) 创建从 0 到 D-1 的连续索引
    
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)   # 从输入张量中加载当前 token 的完整 key 和 value 向量
    
    cache_offsets = slot * D + tl.arange(0, D)   # 计算在 KV 缓存中的存储位置偏移量
    
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)   # 将 key 和 value 存储到对应的缓存位置


# Python 包装函数，负责调用 Triton 内核并进行参数验证
"""
获取输入张量的形状信息
N: token 数量（batch size × sequence length）
num_heads: 注意力头数
head_dim: 每个头的维度
D: 总维度 = num_heads × head_dim

断言检查内存布局是否符合预期：
key/value 的最后一个维度是连续的（stride = 1）
key/value 在头维度的 stride 等于 head_dim
KV 缓存的 stride 等于总维度 D
slot_mapping 的元素数量等于 token 数量 N

key and value:  [N, num_heads, head_dim]
stride(2) = 1 (最后一个维度连续)
stride(1) = head_dim (中间维度的步长等于head_dim)
stride(0) = num_heads × head_dim (第一个维度的步长等于后两个维度大小的乘积)

key.stride(0) = D = num_heads × head_dim
"""
def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1   # K V 的列维度步长为1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim   # K V 的行维度步长为head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)   # 启动 Triton 内核，(N,) 表示启动 N 个线程块，每个处理一个 token


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,   #  KV 头的数量（用于多查询注意力 MQA 或分组查询注意力 GQA）
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])   # 初始化空的 KV 缓存（在实际使用时会被替换为真实的缓存张量）


    """
    Prefix Cache 的 Attention 路径
        Prefill 阶段，如果有 Prefix Cache 命中，流程如下：

        1. prepare_prefill 检测到 cu_seqlens_k[-1] > cu_seqlens_q[-1]
        → 说明部分 token 已缓存
        → 构造 block_tables

        2. Attention.forward:
        a. store_kvcache 写入未缓存部分的 KV（slot_mapping 只包含未缓存的槽位）
        b. block_tables 不为 None，所以把 k, v 替换为 k_cache, v_cache
        c. flash_attn_varlen_func 通过 block_table 读取分页的完整 KV
    
    """
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()   # 获取当前上下文信息（包含 prefill/decode 阶段的元数据）
        
        k_cache, v_cache = self.k_cache, self.v_cache   # 获取当前的 KV 缓存
        
        """
        如果 KV 缓存存在且非空，则将当前的 k, v 存储到缓存中, 这通常在 prefill 阶段执行，为后续的 decode 阶段准备缓存

        第一次 prefill:
        KV 缓存还是空的 torch.tensor([])
        不会执行 store_kvcache
        直接使用输入的 k, v 进行注意力计算
        同时，调度器已经为这次 prefill 分配了缓存空间

        后续 decode 或 prefill:
        KV 缓存已经被设置为实际的缓存张量（非空）
        k_cache.numel() > 0，条件成立
        执行 store_kvcache 将当前的 k, v 存入缓存
        """
        # 写入 KV Cache   store_kvcache 写入未缓存部分的 KV（slot_mapping 只包含未缓存的槽位）
        if k_cache.numel() and v_cache.numel():   
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        
        # 执行 Attention
        if context.is_prefill:
            
            if context.block_tables is not None:    # prefix cache  如果存在 block_tables（表示使用了前缀缓存），则直接使用缓存中的 k, v  这种情况可能出现在续写已有对话时，部分上下文已经缓存
                k, v = k_cache, v_cache
            
            # 当 block_table 不为 None 时，Flash Attention 会从分页的 KV Cache 中读取 K/V，而不是用传入的 k/v 参数。这就是 Prefix Cache 的实现方式。
            o = flash_attn_varlen_func(
                q,   # [total_q, num_heads, head_dim] 
                k,   # [total_k, num_kv_heads, head_dim]
                v,   # [total_k, num_kv_heads, head_dim]
                max_seqlen_q=context.max_seqlen_q,   
                cu_seqlens_q=context.cu_seqlens_q,   # [batch_size + 1]
                max_seqlen_k=context.max_seqlen_k,  
                cu_seqlens_k=context.cu_seqlens_k,   # [batch_size + 1]
                softmax_scale=self.scale, 
                causal=True, 
                block_table=context.block_tables     # [batch_size, max_blocks] 或 None
            )
    
        else:    # decode  q.unsqueeze(1): 将查询张量从 [batch_size, num_heads, head_dim] 扩展为 [batch_size, 1, num_heads, head_dim]
            o = flash_attn_with_kvcache(
                q.unsqueeze(1),    # [batch_size, 1, num_heads, head_dim]
                k_cache,           # [num_blocks, block_size, num_kv_heads, head_dim]
                v_cache,           # [num_blocks, block_size, num_kv_heads, head_dim]
                cache_seqlens=context.context_lens,  # [batch_size] cache_seqlens 告诉 Flash Attention 每个序列当前的长度，避免读取 padding 位置的无效数据
                block_table=context.block_tables,    # [batch_size, max_blocks]
                softmax_scale=self.scale, 
                causal=True
            )

        return o

"""
max_seqlen_q/k: 查询/键的最大序列长度
cu_seqlens_q/k: 累积序列长度，用于处理变长 batch
causal=True: 启用因果注意力（防止看到未来 token）
block_table: 块表，用于管理 PagedAttention 的内存布局

输入张量维度
q: [N, num_heads, head_dim]
N = batch_size × sequence_length（prefill）或 batch_size（decode）
k, v: [N, num_kv_heads, head_dim]
在 MQA/GQA 中，num_kv_heads ≤ num_heads
KV 缓存维度
k_cache, v_cache: [num_blocks, block_size, num_kv_heads, head_dim]
使用 PagedAttention 的块状内存布局
通过 block_tables 映射逻辑序列到物理内存块
输出张量维度
o: [N, num_heads, head_dim]
与输入 q 的维度一致
"""


"""
cache_offsets = slot * D + tl.arange(0, D):

理解这个公式的关键在于：KV Cache 在物理内存上被摊平（Flatten）成了一个巨大的连续向量数组。在 vLLM 的 PagedAttention 设计中，虽然逻辑上我们觉得缓存是“块（Blocks）”，
但在 Triton 内核处理的底层显存里，它通常被看作是一个形状为 (Total_Slots, D) 的二维大矩阵。

下面我用一个具体的数字例子来拆解这个偏移计算：
1. 假设场景参数为了方便计算，
我们设定以下参数：D (每个 Token 的向量长度)：128（假设有 1 个 Head，Head Dim 是 128）。
Block Size (每个块的大小)：16 个 Token。Slot (槽位)：这是全局唯一的索引，代表这个 Token 在整个 KV Cache 显存池中的“房间号”。

2. 内存布局直观图: KV Cache 指针 k_cache_ptr 指向的是一块连续显存。你可以把它想象成一排排长椅子，每把椅子（Slot）能坐一个 Token（长度为 D）。
Slot 0: 占据地址偏移 0 到 127  Slot 1: 占据地址偏移 128 到 255  Slot 2: 占据地址偏移 256 到 383  ...  Slot n: 占据地址偏移 n * D 到 (n+1) * D - 1. 

详细步骤拆解：计算 Slot 5 的位置假设当前处理的 Token 被分配到了 slot = 5。
第一步：计算起始基准（slot * D）我们要找到第 5 个 Token 在大数组里的起点：5 \times 128 = 640这意味着 Slot 5 的数据是从第 640 个浮点数开始存储的。
第二步：生成内部偏移（tl.arange(0, D)）一个 Token 有 D 个维度（128 个数值），我们需要一次性把这 128 个数填进去。tl.arange(0, 128) 会生成一个向量：[0, 1, 2, ..., 127]。
第三步：计算最终物理偏移（cache_offsets）将基准与内部偏移相加：
cache_offsets = 640 + [0, 1, 2, \dots, 127] = [640, 641, 642, \dots, 767]

为什么要这样写？（Triton 的并行魅力）在 Triton 中，
tl.store 是向量化操作。如果没有 + tl.arange：你只能存一个标量（一个数）。
有了 + tl.arange(0, D)：Triton 知道你现在要操作的是一整块连续的显存（长度为 D）。
GPU 会利用其宽内存总线，在一个指令周期内尽可能多地写入这些数据，这比循环写入 128 次要快得多。
总结slot * D 定位到哪一个 Token，而 tl.arange(0, D) 负责覆盖该 Token 的所有维度。
延伸思考：这个 slot 是怎么来的？它是通过 Block_ID * Block_Size + Token_Offset_In_Block 计算出来的全局索引。通过这种扁平化映射，Triton 内核就不需要关心复杂的“块”逻辑，只需要关心“我该写到哪个槽位”即可。



"""