from collections import deque   # deque（双端队列），用于高效地在队列两端进行添加和删除操作。
import xxhash   # 快速的非加密哈希算法库，用于计算 token 序列的哈希值。
import numpy as np

from nanovllm.engine.sequence import Sequence


# 定义 Block 类，表示内存块的基本单元。
class Block:

    def __init__(self, block_id):
        """
        block_id: 块的唯一标识符
        ref_count: 引用计数，跟踪有多少序列正在使用这个块
        hash: 块内容的链式哈希值，初始为 -1 表示无效
        token_ids: 存储在这个块中的 token ID 列表，（用于校验）
        """
        self.block_id = block_id
        self.ref_count = 0   # 支持块共享。多个请求如果有相同的 prefix，可以共享同一个块
        self.hash = -1   # 用于 Prefix Cache。满块才计算哈希，未满的块（开放块）hash 为 -1
        self.token_ids = []   # 存储块内 token，用于哈希碰撞时的内容校验

    def update(self, hash: int, token_ids: list[int]):
        """
        update 方法用于更新块的内容：

        设置新的哈希值和 token IDs
        当块被填充完整时调用此方法
        """
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        """
        reset 方法重置块的状态：

        引用计数设为 1（即将被分配使用）
        哈希值重置为 -1
        清空 token IDs 列表
        """
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


# 定义 BlockManager 类，负责管理所有内存块的分配和释放。
class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        '''
        block_size: 每个块能存储的 token 数量
        blocks: 包含所有 Block 对象的列表
        hash_to_block_id: 哈希值到块 ID 的映射字典，用于块缓存
        free_block_ids: 空闲块 ID 的双端队列
        used_block_ids: 正在使用的块 ID 集合
        '''
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()   # 一个块要么在空闲队列，要么在已用集合。

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        """
        compute_hash 类方法计算 token 序列的哈希值：
        prefix: int = -1 参数的作用是实现分层哈希（hierarchical hashing）或前缀哈希（prefix hashing）。

        构建块链的哈希依赖关系：每个完整块的哈希值不仅基于自身的 token IDs，还基于前一个块的哈希值。这样形成了一个哈希链，确保整个序列的完整性。
        避免哈希冲突：即使两个不同的块包含相同的 token IDs，但如果它们在序列中的位置不同（前缀不同），它们的最终哈希值也会不同。
        这种设计使得块缓存系统能够安全地复用块，因为只有当块内容相同且前缀上下文也相同时，才能认为是真正的重复，可以安全复用。这大大提高了缓存的安全性和有效性。

        序列 A: [1, 2, 3, 4, 5, 6, 7, 8]  → 块 [1,2,3,4] 和 [5,6,7,8]
        序列 B: [1, 2, 3, 4, 9, 10, 11, 12] → 块 [1,2,3,4] 和 [9,10,11,12]
        如果只对每个块内的 token 做哈希，两个序列的第一个块哈希值一样。但如果：

        序列 C: [0, 2, 3, 4, 5, 6, 7, 8]  → 块 [0,2,3,4] 和 [5,6,7,8]
        序列 C 的第二个块 token 和序列 A 一样，但它们的 prefix 不同，KV 值是不同的（因为 attention 是 causal 的）。
        比如第二个块的5，embedding和position相同，但是在计算K = WK * H时，隐层状态H结合了所有的前驱token.


        创建 xxHash64 哈希对象
        如果提供了前缀哈希值（prefix != -1），先将其作为前缀加入哈希计算
        将 token IDs 转换为 NumPy 数组的字节表示并加入哈希
        返回最终的整数哈希值

        这样，相同的块内容但不同的 prefix，会得到不同的哈希值。只有 prefix 也相同时，哈希值才相同
        """
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block:
        """
        _allocate_block 私有方法分配指定的块：

        断言该块当前引用计数为 0（确保是空闲的）
        重置块状态
        从空闲队列中移除该块 ID
        将块 ID 添加到已使用集合中
        返回分配的块对象
        
        """
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    def _deallocate_block(self, block_id: int) -> Block:
        """
        _deallocate_block 私有方法释放指定的块：

        断言该块引用计数为 0（确保可以安全释放）
        从已使用集合中移除块 ID
        将块 ID 添加回空闲队列末尾
        """
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> bool:
        """
        can_allocate 方法检查是否有足够的空闲块来分配给序列：

        比较空闲块数量是否大于等于序列需要的块数
        """
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence):
        """
        allocate 方法为序列分配块：

        断言序列当前没有块表（确保是新分配）
        初始化前缀哈希为 -1
        初始化缓存未命中标志为 False
        """
        assert not seq.block_table
        h = -1
        cache_miss = False

        for i in range(seq.num_blocks):   # 遍历序列需要的所有块
            token_ids = seq.block(i)      # 获取第 i 个块的 token IDs
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1   # 如果块是完整的（长度等于 block_size），计算其哈希值（包含前缀），否则哈希值设为 -1（不完整块不参与缓存）
            
            block_id = self.hash_to_block_id.get(h, -1)   # 尝试从哈希映射中获取对应的块 ID
            
            # 如果找不到块 ID 或找到的块内容不匹配，则标记为缓存未命中
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True   # 一旦某个块未命中，后续所有块都按未命中处理。这是因为链式哈希的性质，前面不一样，后面即使 token 相同，哈希值也不同。
            
            # 缓存未命中：从空闲队列头部取一个新块进行分配
            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            # 缓存命中：
            else:
                seq.num_cached_tokens += self.block_size   # 增加序列的缓存 token 计数
                
                # 如果块已在使用中，增加其引用计数
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:   # 如果块不在使用中（可能在空闲队列中），重新分配它
                    block = self._allocate_block(block_id)
            
            # 如果块是完整的（h != -1），更新块内容并建立哈希映射
            # 不完整的块不参与缓存，比如序列的最后一个块，一定是cache_miss = True，分配一个新块，然后添加到seq.block_table中
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            
            # 将块 ID 添加到序列的块表中
            seq.block_table.append(block_id)

    def deallocate(self, seq: Sequence):
        """
        deallocate 方法释放序列占用的所有块：

        反向遍历块表（确保正确处理引用计数）
        减少每个块的引用计数
        如果引用计数变为 0，释放该块
        重置缓存 token 计数
        清空块表

        在推理系统中，越靠后的块越“新”，越容易被彻底释放（引用计数归零）；
        而越靠前的块越“老”，可能正被其他请求作为前缀共享。
        从最容易释放的部分开始处理，是一种更稳健的资源回收策略。


        """
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    # can_append、may_appen 这两个函数是 decode 阶段里 “是否能再走一步（生成next token）” 和“确认这一步后的 KV 块状态更新”的配套
    def can_append(self, seq: Sequence) -> bool:
        """
        检查是否可以向序列追加新的 token（即是否需要分配新块）, 只做可行性判断，不改状态

        当 len(seq) % block_size == 1 时，表示“这次 decode 后会进入一个新块”，需要至少 1 个空闲块。
        其他情况不需要新块，可直接 append。
        实现里用了 Python 的布尔转整数技巧：
        True 当作 1，False 当作 0。

        # 如果下一个 token 是新块的第一个，需要有空闲块  len(self.free_block_ids) >= 1
        """
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)


    def may_append(self, seq: Sequence):
        """
        may_append 方法处理向序列追加 token , 在确认要 decode 后，真正维护 block 元数据

        情况1：序列长度模 block_size 等于 1   -> 给序列 block_table 追加一个新块（因为新 token 落在新块里)
        这意味着刚填满一个块，需要分配新块
        断言最后一个块已有有效哈希（已填满）
        分配新的空闲块并添加到块表

        
        情况2：序列长度模 block_size 等于 0   -> 说明刚好把最后一个块填满了，计算哈希并写入 hash_to_block_id（使后续可复用）
        这意味着刚刚填满了最后一个块
        断言最后一个块哈希为 -1（之前是不完整的）
        获取最后一个块的完整 token IDs
        计算前缀哈希（如果是第一个块则为 -1，否则用前一个块的哈希）
        计算完整哈希并更新块内容
        建立哈希到块 ID 的映射


        情况3：其他情况（块还未填满）  -> 块仍未填满，只保持中间态

        断言最后一个块哈希为 -1（保持不完整状态）
        不需要特殊处理，块会在后续填充完整时处理
        
        """
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]   # seq的最后一个block
        
        # 新块的第一个 token，需要分配新块
        if len(seq) % self.block_size == 1:
            assert last_block.hash != -1   # 上一个块必须已定稿
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        
        # 块刚满，需要定稿（计算哈希并登记）
        elif len(seq) % self.block_size == 0:
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks-1)   # 块索引是从 0 开始的，而 num_blocks 表示块的总数
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1   # 计算前一个块的哈希值
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        
        else:
            # 还在当前块内，不需要操作
            assert last_block.hash == -1


"""
开放块：hash = -1，还在被写入，内容可能变化
定稿块：hash != -1，内容固定，可以被其他请求共享
为什么要区分？因为 Prefix Cache 的正确性依赖于此。只有定稿块的内容是确定的，才能安全地被其他请求复用。如果一个块还在被写入，另一个请求来复用它，后续写入会破坏共享块的内容。

分配时：开放块（hash = -1）
     ↓
填满时：定稿块（hash = 计算值，登记到映射）
     ↓
回收时：ref_count--，降到 0 则移回 free


假设 block_size = 256，两个请求 S1 和 S2：
S1: 600 个 token，前 512 和 S2 相同
S2: 520 个 token，前 512 和 S1 相同

S1 先 Prefill：
块划分: [0..255], [256..511], [512..599]
分配:
  块 0 (256 tokens) → 计算 h0，分配 block_id=a，登记 hash_to_block[h0]=a
  块 1 (256 tokens) → 计算 h1(prefix=h0)，分配 block_id=b，登记 hash_to_block[h1]=b  
  块 2 (88 tokens)  → 开放块，hash=-1，分配 block_id=c
S1.block_table = [a, b, c]
S1.num_cached_tokens = 0


S2 后 Prefill：
块划分: [0..255], [256..511], [512..519]
分配:
  块 0 (256 tokens) → 计算 h0，查到 block_id=a，内容一致 → 命中！
                      ref_count++ (a.ref_count = 2)
                      num_cached_tokens += 256
  块 1 (256 tokens) → 计算 h1，查到 block_id=b，内容一致 → 命中！
                      ref_count++ (b.ref_count = 2)
                      num_cached_tokens += 256
  块 2 (8 tokens)   → 开放块，不计算哈希，分配新块 block_id=d
S2.block_table = [a, b, d]
S2.num_cached_tokens = 512

S2 命中了 S1 的前两个块，省去了 512 个 token 的 KV 计算。
"""
