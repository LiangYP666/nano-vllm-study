import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


"""
https://zhuanlan.zhihu.com/p/1977336847567983629
https://zhuanlan.zhihu.com/p/622212228

实现了支持张量并行（Tensor Parallelism）的线性层
当模型太大单卡放不下，或者想提升吞吐量时，需要把模型切分到多张卡上。
张量并行（Tensor Parallelism）是最常用的方案，核心思想是把矩阵乘法拆分到多卡并行计算。


线性层的计算是 Y = XW + b，其中 X 是输入，W 是权重，b 是偏置。

列并行（Column Parallel）：把权重 W 按列切分

W = [W_0 | W_1 | ... | W_{n-1}]   每个 rank 持有 W_i

每个 rank 计算: Y_i = X @ W_i
最终输出: Y = [Y_0 | Y_1 | ... | Y_{n-1}]  (沿特征维拼接)
输入 X 在所有 rank 上是完整的（或者说每个 rank 都有一份拷贝），输出 Y 是分片的。

行并行（Row Parallel）：把权重 W 按行切分

W = [W_0]
    [W_1]
    [...]
    [W_{n-1}]   每个 rank 持有 W_i

输入也要对应切分: X = [X_0 | X_1 | ... | X_{n-1}]
每个 rank 计算: Y_i = X_i @ W_i
最终输出: Y = sum(Y_0, Y_1, ..., Y_{n-1})  (需要 all_reduce)
行并行需要通信来聚合结果。


为什么需要两种并行
Transformer 的 FFN 层有两个线性变换：

hidden → intermediate → hidden
如果都用列并行，第一层的输出是分片的，第二层的输入也是分片的，需要先 all_gather 再计算。如果都用行并行，每层都要 all_reduce。

最优方案是交替使用：第一层用列并行，输出分片；第二层用行并行，直接接收分片输入，最后 all_reduce 一次。这样每个 FFN block 只需要一次通信。

"""


def divide(numerator, denominator):

    # 断言检查：确保分子能被分母整除，这是张量并行的基本要求
    # 如果不能整除，说明维度无法均匀分配到各个GPU上，会导致错误
    assert numerator % denominator == 0

    # # 返回整数除法结果，用于计算每个GPU应该处理的维度大小
    return numerator // denominator


class LinearBase(nn.Module):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ):
        super().__init__()
        self.tp_dim = tp_dim   # 张量并行的分割维度信息
        self.tp_rank = dist.get_rank()   # 获取当前进程在分布式组中的rank（编号）
        self.tp_size = dist.get_world_size()   # 获取分布式组的总进程数（即GPU数量）

        self.weight = nn.Parameter(torch.empty(output_size, input_size))   # 创建权重参数，形状为(output_size, input_size)，注意PyTorch的线性层权重是转置存储的
        
        # weight_loader 是一个自定义的加载函数，用于从完整权重中提取当前 rank 的分片
        self.weight.weight_loader = self.weight_loader
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplicatedLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)   #  调用基类初始化，不指定tp_dim（即None），表示不进行张量并行分割

    # 权重加载方法：将完整的预训练权重直接复制到当前参数
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight)   # 直接将加载的完整权重复制到参数数据中

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # # 使用F.linear执行y = x @ weight.T + bias操作
        return F.linear(x, self.weight, self.bias)


class ColumnParallelLinear(LinearBase):
    """
    PyTorch Linear 的权重存储形状是 W: (out_features, in_features)，列并行对应的是切分 第 0 维（权重矩阵W的行维度）
    W^T: (in_features, out_features)   切分W^T矩阵的列维度
    对应https://zhuanlan.zhihu.com/p/622212228  1.2


    构造时 output_size 除以 tp_size，每个 rank 只持有一部分输出维度。weight_loader 从完整权重中切出对应的分片。
    前向传播就是普通的 F.linear，不需要通信。
    """

    def __init__(
        self,
        input_size: int,   # 输入维度（完整维度）
        output_size: int,  # 输出维度（完整维度）
        bias: bool = False,  # 是否使用偏置
    ):
        tp_size = dist.get_world_size()    # 获取张量并行的总GPU数量

        # - output_size除以tp_size（每个GPU只负责部分输出）
        # - tp_dim=0表示在输出维度（权重矩阵第0维）上进行分割
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    #  权重加载方法：从完整权重中提取当前GPU对应的分片
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data   # 获取当前参数的数据引用
        shard_size = param_data.size(self.tp_dim)   # 计算每个GPU应该获得的分片大小（在tp_dim维度上）
        start_idx = self.tp_rank * shard_size   # 计算当前GPU对应的起始索引位置
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)   # 从完整权重中提取对应分片（narrow操作在指定维度上切片）
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)   # 前向传播：由于输入是完整的，权重是分片的，输出自然也是分片的， 执行线性变换，结果是分片的输出


class MergedColumnParallelLinear(ColumnParallelLinear):
    """
    MLP 层的 gate 和 up 投影可以合并成一个大矩阵
    它保证了即使在多卡并行的情况下，每一个逻辑层（Gate 或 Up）的计算都能均匀地分布在所有 GPU 上

    output_sizes 是一个列表，比如 [intermediate_size, intermediate_size] 表示 gate 和 up 两个投影的输出维度。
    weight_loader 多了一个 loaded_shard_id 参数，指定当前加载的是第几个子模块的权重（0 表示 gate，1 表示 up）。
    """

    def __init__(
        self,
        input_size: int,   # 输入维度
        output_sizes: list[int],
        bias: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        param_data = param.data
        
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        
        param_data.copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):
    """
    QKVParallelLinear 是 Transformer 模型中自注意力机制（Self-Attention）的核心组件。
    它的任务是处理输入的隐藏向量（Hidden States），并同时生成 Query (Q)、Key (K) 和 Value (V)。

    在分布式训练中，由于 Q、K、V 的参数量巨大，
    我们通常采用**列并行（Column Parallelism）**的方式将它们切分到不同的 GPU 上。

    在现代模型（如 Llama 3）中，常使用 Grouped Query Attention (GQA)，即 Q 的头数多，K/V 的头数少。
    此代码通过 total_num_kv_heads 支持了这种非对称结构。
    
    """
    def __init__(
        self,
        hidden_size: int,   # 输入维度（如 4096）
        head_size: int,     # 每个 Head 的维度（如 128）
        total_num_heads: int,  # Q 的总头数（如 32）
        total_num_kv_heads: int | None = None,   # K/V 的总头数（用于 GQA 机制，默认为 None 即与 Q 相同）
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()   # 获取 GPU 数量（假设为 4）
        total_num_kv_heads = total_num_kv_heads or total_num_heads   # 如果没传，KV 头数 = Q 头数
        
        self.head_size = head_size
        
        # 【核心逻辑】计算当前显卡负责的头数
        # divide 确保头数能被 GPU 数量整除
        self.num_heads = divide(total_num_heads, tp_size)   # 每张卡分到的 Q 头数
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)   # 每张卡分到的 KV 头数
        
        # 计算逻辑上的总输出大小：(Q头数 + K头数 + V头数) * 每个头的维度
        # 注意：这里计算的是全量参数的总和
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size

        # # 调用父类 ColumnParallelLinear，由于是列并行，实际创建的权重是 (output_size/tp_size, hidden_size)
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        """
        预训练权重通常是以 Q, K, V 独立张量的形式存在的，但为了计算效率，我们需要把它们拼在一起

        QKV 合并后的布局是 [Q | K | V]^T，每个部分按 head 数切分。loaded_shard_id 用字符串 “q”/“k”/“v” 来区分。
        """
        
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        
        # 1. 确定当前 shard 在“本地 GPU 参数”中的相对起始位置和大小
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        
        # 2. 定位当前 GPU 内部的内存切片
        # narrow(维度, 起始位置, 长度)
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        
        # 3. 从外部加载的完整权重中，切出属于当前 GPU Rank 的那一块
        # chunk(份数, 维度)[编号]
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        
        param_data.copy_(loaded_weight)



class RowParallelLinear(LinearBase):
    """
    相对于 ColumnParallelLinear（列并行），RowParallelLinear（行并行）通常用于多层感知机（MLP）或注意力机制的最后一个线性层。
    它的核心逻辑是：将权重矩阵的输入维度切分到不同 GPU，各卡并行计算部分乘积，最后通过 all_reduce 把结果累加。
    
    PyTorch Linear 的权重存储形状是 W: (out_features, in_features)，行并行对应的是切分 第 1 维（权重矩阵的列维度）
    W^T: (in_features, out_features)   切分W^T矩阵的行维度
    对应https://zhuanlan.zhihu.com/p/622212228  1.1

    构造时 input_size 除以 tp_size。注意权重的切分维度是 1（输入维度），因为 PyTorch 的线性层权重形状是 [output_size, input_size]。
    前向传播后需要 all_reduce 聚合各 rank 的部分结果。bias 只在 rank 0 加，避免重复加。
    """
    def __init__(
        self,
        input_size: int,   # 逻辑上的总输入维度（例如 4096）
        output_size: int,  # 逻辑上的总输出维度（例如 1024）
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()   # 获取 GPU 总数（假设为 2）
        
        # 调用基类，关键点：
        # 1. 传入的 input_size 变成原来的 1/tp_size（每卡只负责一部分输入）
        # 2. tp_dim=1 表示在权重的第 1 维（输入维）进行切分
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    # 由于 PyTorch Linear 的权重存储形状是 (out_features, in_features)，行并行对应的是切分 第 1 维
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data

        # tp_dim 为 1，获取当前 GPU 负责的输入分片大小
        shard_size = param_data.size(self.tp_dim)

        # 计算当前 rank 应该从完整权重的哪个位置开始切
        start_idx = self.tp_rank * shard_size
        
        # 在第 1 维进行切片（narrow）
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        
        # 将切好的分片复制到当前 GPU 的参数中
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # 1. 局部线性计算
        # 注意：bias 只在 rank 0 上添加，防止 all_reduce 后偏置被重复累加了 tp_size 次
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        
        # 2. 通讯同步
        if self.tp_size > 1:

            # 将所有 GPU 计算出的局部 y 进行求和累加
            dist.all_reduce(y)
        
        return y
