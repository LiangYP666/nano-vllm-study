import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


# Embedding层：使用 VocabParallelEmbedding（输入嵌入并行化）
# LM Head层：使用 ParallelLMHead（输出预测并行化）
# 这两个类都基于张量并行（Tensor Parallelism）策略，将词汇表维度在多个GPU上进行切分

class VocabParallelEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        """
        将总词汇表大小 num_embeddings 均匀分配给 tp_size 个GPU
        每个GPU只存储自己负责的那部分词汇表对应的嵌入权重, 避免单个GPU存储完整的大型词汇表嵌入矩阵

        每个 rank 只持有词表的一部分。前向时：
        检查输入 token id 是否在当前 rank 的范围内
        在范围内的正常查表，不在范围内的置零
        all_reduce 聚合所有 rank 的结果
        """
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        
        self.weight.weight_loader = self.weight_loader


    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """
        从完整权重中提取当前GPU负责的切片
        param: 当前GPU上的参数，形状为 [num_embeddings_per_partition, embedding_dim]
        loaded_weight: 完整的权重张量，形状为 [num_embeddings, embedding_dim]

        E_p = num_embeddings_per_partition = num_embeddings // tp_size
        D = embedding_dim
        """
        param_data = param.data   # 获取参数的数据指针，param_data 形状：[E_p, D]
        shard_size = param_data.size(0)   # shard_size = E_p，即当前GPU负责的词汇表大小
        start_idx = self.tp_rank * shard_size   # 计算当前GPU在完整词汇表中的起始索引
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)   # 从维度0（词汇表维度）提取切片， 输入：loaded_weight 形状 [E, D] （E = total vocab size） 输出：loaded_weight 形状 [E_p, D]
        # 提取范围：[start_idx : start_idx + shard_size]
        param_data.copy_(loaded_weight)   # [E_p, D]


    def forward(self, x: torch.Tensor):
        """
        执行词汇表并行嵌入操作
        x 是token ID张量，形状通常为 [batch_size, seq_len] 或 [total_tokens]

        mask计算：创建布尔掩码，标识哪些token属于当前GPU负责的词汇范围
        mask 形状与 x 相同，例如 [B, S] 或 [T]
        mask[i] = True 表示 x[i] 属于当前GPU的词汇范围 [vocab_start_idx, vocab_end_idx)
        
        x 形状为[B, S] OR [T], 里面是token ID, self.vocab_start_idx 和 self.vocab_end_idx也是对应的token ID，
        """
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)   # 重映射token ID：将全局token ID转换为局部token ID， x 形状保持不变，但值被重映射到 [0, E_p) 范围
        y = F.embedding(x, self.weight)   # 使用重映射后的token ID进行嵌入查找，y的形状与输入 x 的形状加上嵌入维度，例如 [B, S, D] 或 [T, D]
        
        if self.tp_size > 1:
            # fix : mask.unsqueeze(1) -> mask.unsqueeze(-1)
            y = mask.unsqueeze(-1) * y   # 应用掩码：将不属于当前GPU范围的嵌入向量置零 mask.unsqueeze(1)：将mask从 [B, S] 扩展为 [B, S, 1] 或从 [T] 扩展为 [T, 1]
            dist.all_reduce(y)   # 所有GPU执行all_reduce操作，将结果相加； 每个GPU只对属于自己的token提供有效嵌入向量，其他位置为0；all_reduce后，每个GPU都得到完整的、正确的嵌入结果； y 形状不变，但现在包含了所有token的正确嵌入

        return y


class ParallelLMHead(VocabParallelEmbedding):
    """
    ParallelLMHead 继承自 VocabParallelEmbedm，这意味着它复用了词汇表并行切分的逻辑
    ParallelLMHead 确实是在Transformer最后一层之后调用的，负责将隐藏状态转换为词汇表上的概率分布（logits），
    并通过张量并行技术处理大型词汇表。
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        context = get_context()   # 从全局上下文获取当前执行阶段信息, 上下文在 ModelRunner.prepare_prefill 或 prepare_decode 中设置
        
        """
        在预填充（prefill）阶段：

        输入是完整的prompt序列，比如 [B=2, S=100, D=4096]
        但只需要最后一个token的预测结果用于生成下一个token
        如果计算所有100个位置的logits，会浪费大量计算资源

        context.cu_seqlens_q: 累积序列长度，例如 [0, 50, 150] 表示两个序列长度分别为50和100
        context.cu_seqlens_q[1:] - 1: 获取每个序列最后一个token的索引 [49, 149]
        x[last_indices]: 只提取这些位置的隐藏状态，形状从[B=2, S=100, D=4096] 变为 [B, D]



        refill 时，hidden states 包含所有序列的所有 token，但我们只需要每个序列最后一个位置的 logits（用于采样下一个 token）。cu_seqlens_q[1:] - 1 正好是每个序列的最后一个索引。

        多卡时，每个 rank 计算的 logits 只覆盖部分词表。
        用 dist.gather 把所有分片收集到 rank 0，拼接成完整的词表维度。
        
        """
        if context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        
        # logits = x @ weight.T   x 形状：[num_effective_tokens, D]    self.weight 形状：[vocab_per_gpu, D]
        # 输出 logits 形状：[num_effective_tokens, vocab_per_gpu]
        logits = F.linear(x, self.weight)
        
        if self.tp_size > 1:
            # 只有rank 0需要接收所有GPU的结果, 创建 tp_size 个与本地logits相同形状的空张量
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            
            # 所有GPU将自己的logits发送给rank 0, rank 0将收到的数据存入 all_logits 列表中, 其他rank的 all_logits 保持为None
            dist.gather(logits, all_logits, 0)
            
            # rank 0将所有GPU的logits在词汇维度（-1）上拼接, 最终得到完整的logits：[num_effective_tokens, total_vocab_size], 其他rank返回None（因为只有rank 0需要采样）
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        
        return logits
    

    """
    通信模式总结
    层类型	         切分方式	       通信操作	      时机
    ColumnParallel	输出维	            无	          -
    RowParallel	    输入维	        all_reduce	  forward 后
    VocabParallelEmbedding	词表维	all_reduce	  forward 后
    ParallelLMHead	词表维	 gather (到 rank 0)	  forward 后
    
    """
