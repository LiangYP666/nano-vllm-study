from collections import deque   # 双端队列 deque，用于高效地在队首/队尾插入和弹出序列。

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager   # 导入 KV cache block 管理器，负责内存块分配/回收与可行性判断。

"""
Scheduler(调度器)负责请求的下发与执行组织，内部维护两个队列：running队列和waiting队列，多个请求在这两个队列之间轮转。
调度逻辑默认采用prefill优先策略，即当收到新的prefill请求时，可打断当前正在进行的decode执行，被中断的请求将被移入waiting队列。
抢占逻辑为：当请求执行资源不足时，按照入队顺序将running队列中后进入的请求转移至waiting队列。
"""

class Scheduler:
    """
    调度器类，核心职责是决定每轮要执行哪些 Sequence
    """

    def __init__(self, config: Config):
        # 这两个参数控制了每步的 batch 大小
        self.max_num_seqs = config.max_num_seqs   # 限制同时处理的最大请求数; 每轮最多调度多少条序列（batch 内 sequence 数上限）
        self.max_num_batched_tokens = config.max_num_batched_tokens   # 限制一步最多处理的 token 数; 每轮最多处理多少 token（batch token 总量上限）
        self.eos = config.eos   # 记录 EOS token id，用于完成判定
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)   # 初始化 block 管理器，传入总块数和每块大小，供 KV cache 分配逻辑使用。
        self.waiting: deque[Sequence] = deque()   # 等待队列：尚未运行或被抢占后回到等待态的序列。
        self.running: deque[Sequence] = deque()   # 运行队列：当前拥有资源、可参与 decode 的序列。


    def is_finished(self):
        return not self.waiting and not self.running   # 如果等待队列和运行队列都为空，没有剩余任务, 表示所有序列都已完成。


    def add(self, seq: Sequence):
        self.waiting.append(seq)   # 添加新请求序列，新序列进入等待队列队尾，等待被调度。


    def schedule(self) -> tuple[list[Sequence], bool]:   # 核心调度函数；返回 (本轮调度序列列表, 是否prefill阶段)
        # A. prefill
        scheduled_seqs = []   # 本轮被选中的序列列表
        num_seqs = 0   # 本轮已调度序列计数
        num_batched_tokens = 0   # 本轮累计 token 计数（主要约束 prefill）
        
        while self.waiting and num_seqs < self.max_num_seqs:   # 只要有等待序列且未超过 sequence 上限，就继续尝试 prefill
            seq = self.waiting[0]   # 取队首候选seq

            # 两个拦截条件：加上该序列后 token 超限；KV block 不足以分配给该序列。任一成立就不能继续 prefill
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break   # prefill 循环停止；后续转向 decode 逻辑。

            num_seqs += 1   # 本轮调度序列数 +1
            self.block_manager.allocate(seq)   # 正式为序列分配 KV cache block
            num_batched_tokens += len(seq) - seq.num_cached_tokens   # 只累计“新增计算”的 token 数（总长减去已缓存部分） 因为 Prefix Cache 命中的部分不需要重新计算，只计入实际要处理的 token 数
            seq.status = SequenceStatus.RUNNING   # 序列状态切到运行中
            self.waiting.popleft()   # 从等待队列队首移除该序列
            self.running.append(seq) # 放入运行队列队尾
            scheduled_seqs.append(seq)   # 记录到本轮返回结果中
        
        if scheduled_seqs:   # 若 prefill 阶段至少调度到一条序列
            return scheduled_seqs, True   # 直接返回，第二个值 True 表示这是 prefill batch


        # B. decode  prefill 未调度到任务时，进入 decode 调度
        while self.running and num_seqs < self.max_num_seqs:   # 只要还有运行序列且未达上限，就从 running 中选序列 decode
            seq = self.running.popleft()   # 取出一个运行序列尝试追加一个 token
            
            while not self.block_manager.can_append(seq):   # 如果当前内存条件不允许给该序列 append（通常是空间紧张），进入抢占流程, 队列尾部的释放block, 直到满足当前seq的运行空间，如果running为空还不满足，则放弃该 seq 本轮 decode. 
                if self.running:   # 释放资源的方式是抢占：把某个请求踢回 waiting 队列，释放它的块, 若还有其他运行序列可被抢占
                    self.preempt(self.running.pop())   # 抢占队尾的另一个运行序列（释放其 block，并放回 waiting 头部）
                else:
                    self.preempt(seq)   # 没有其他序列可抢占了。说明它这轮也跑不了。
                    break   # 跳出 while not can_append 循环，放弃该 seq 本轮 decode
            
            else:   # 表示已经满足 can_append，有足够的块
                num_seqs += 1   # 本轮 decode 成功调度数 +1
                self.block_manager.may_append(seq)   # 通知 block 管理器：该序列本轮将 append（可能更新内部占用状态/预留）。
                scheduled_seqs.append(seq)   # 加入本轮要执行 decode 的序列列表。
        
        assert scheduled_seqs   # 断言本轮至少调度到一个序列；否则说明系统状态异常（既无法 prefill 也无法 decode）。
        
        self.running.extendleft(reversed(scheduled_seqs))   # 把本轮调度成功的序列按原顺序放回 running 队列前部。extendleft 会逆序插入，所以先 reversed 来抵消逆序，保持调度顺序稳定。
        
        return scheduled_seqs, False   # 返回 decode 调度结果，第二个值 False 表示非 prefill。


    def preempt(self, seq: Sequence):  
        """定义抢占逻辑"""
        seq.status = SequenceStatus.WAITING   # 被抢占序列回到等待状态
        self.block_manager.deallocate(seq)    # 释放其占用的 KV block 资源
        self.waiting.appendleft(seq)   # 放回等待队列头部，给它较高的再次调度优先级。被抢占的请求会被放到 waiting 队首而不是队尾。这保证了公平性，不会让一个请求被反复抢占而饿死


    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        """每轮模型推理后处理：把新 token 写回序列，并处理完成逻辑。"""
        for seq, token_id in zip(seqs, token_ids):   # 遍历本轮每个序列与其生成 token
            seq.append_token(token_id)   # 把新 token 追加到序列中，更新序列内容/计数。
            
            # 完成条件二选一：未忽略 EOS 且生成到 EOS；completion token 数达到 max_tokens 上限。
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)   # 回收该完成序列占用的 KV block。
                self.running.remove(seq)   # 从 running 队列移除完成序列


"""
schedule 在 decode 阶段遇到“当前序列无法 append”时，不是立刻放弃，而是先抢占别人给它腾资源。
抢占顺序是 running.pop()，即后进入 running 的先被抢占（近似 LIFO 牺牲者）。
如果连别人都抢完了还不行，就抢占自己，避免死循环。
成功 append 的序列会通过 may_append 更新 block 状态，再放回 running 头部（配合 extendleft(reversed(...)) 保持顺序稳定）。



schedule() 被调用
    ├─ waiting 非空？
    │   ├─ 是：尝试 Prefill admit
    │   │       逐个检查 waiting 队首
    │   │       满足约束则 allocate + RUNNING + 移入 running
    │   │       返回 (scheduled, is_prefill=True)
    │   └─ 否：进入 Decode
    │           逐个处理 running
    │           需要新块但没有？抢占其他请求或自抢占
    │           may_append
    │           返回 (scheduled, is_prefill=False)
    │
postprocess() 被调用
    ├─ 追加 token
    └─ 检查终止，deallocate + FINISHED

"""
