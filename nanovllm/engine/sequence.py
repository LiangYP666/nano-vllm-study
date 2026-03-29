from copy import copy   # 用于创建对象的浅拷贝。
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams

# WAITING: 等待状态（在队列中等待处理）
# RUNNING: 运行状态（正在被处理）
# FINISHED: 完成状态（生成已完成）
class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


"""
Sequence 类用于表示一个文本序列（包含提示词和生成的token）。
"""
class Sequence:
    block_size = 256   # 类变量，每个内存块的大小为256个token，用于KV缓存管理
    counter = count()  # 类变量，创建一个全局计数器，用于为每个序列分配唯一的ID。

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        """
        初始化方法，接收token ID列表和采样参数。
        
        block_table 存的是逻辑块到物理块的映射。比如 seq.block_table = [5, 12, 3] 表示：

        序列的第 0 个逻辑块存在物理块 5
        序列的第 1 个逻辑块存在物理块 12
        序列的第 2 个逻辑块存在物理块 3

        """
        self.seq_id = next(Sequence.counter)   # 为当前序列分配唯一的序列ID
        self.status = SequenceStatus.WAITING   # 初始化序列状态为等待状态。
        self.token_ids = copy(token_ids)       # 创建输入token ID列表的浅拷贝。
        self.last_token = token_ids[-1]        # 记录最后一个token ID，用于后续的token生成。
        self.num_tokens = len(self.token_ids)  # 记录当前序列的总token数量。
        self.num_prompt_tokens = len(token_ids) # 记录提示词的token数量（初始时整个序列都是提示词）。
        self.num_cached_tokens = 0   # Prefix Cache 命中的 token 数
        
        self.block_table = []   # 初始化块表为空列表，用于跟踪KV缓存的内存块分配。 记录这个请求占用了哪些物理内存块， 存的是block id 
        
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    # 实现长度协议，返回序列的总token数。
    def __len__(self):
        return self.num_tokens   

    # 实现索引协议，允许通过索引访问token IDs。
    def __getitem__(self, key):
        return self.token_ids[key]

    # 属性方法，检查序列是否已完成。
    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    # 属性方法，计算已生成的completion token数量。
    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    # 属性方法，返回提示词部分的token IDs。
    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    # 属性方法，返回生成部分的token IDs。
    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    # 属性方法，计算已缓存的块数量。
    @property
    def num_cached_blocks(self):
        return self.num_cached_tokens // self.block_size

    # 属性方法，计算总共需要的块数量（向上取整）。
    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    # 属性方法，计算最后一个块中的token数量。
    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    # 方法返回第i个块中的token IDs，并进行边界检查。
    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    # 向序列末尾添加新token，并更新相关状态。
    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    # 自定义序列化方法，优化内存使用：如果还没有生成completion tokens，则保存完整token列表；否则只保存最后一个token。
    def __getstate__(self):
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table,
                self.token_ids if self.num_completion_tokens == 0 else self.last_token)
    # 自定义反序列化方法，根据保存的状态恢复对象。
    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table = state[:-1]
        if self.num_completion_tokens == 0:
            self.token_ids = state[-1]
        else:
            self.last_token = state[-1]

"""
通过实现 getstate 和 setstate 方法，我们可以控制：

哪些数据需要保存
如何组织保存的数据格式
如何从保存的数据恢复对象
"""