import pickle   # 用于序列化和反序列化 Python 对象，主要用于进程间通信时的数据传输
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory   # 多进程同步事件和共享内存模块，用于多进程间的同步和数据共享

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


"""
Model Runner（模型执行器）主要完成模型的前向运算。把调度器选出的请求送入模型执行。

调度器选出了本步要执行的请求，BlockManager 分配了 KV Cache 的物理块。
现在需要把这些信息转换成模型能接受的输入格式，执行前向传播，然后采样得到下一个 token。

当TP > 1时，通过multiprocessing管理各rank之间的协作。
rank 0创建的Model Runner接收seqs数据，并通过SharedMemory与其他进程共享该数据，仅rank 0返回计算结果。Model Runner的关键函数为run

"""

class ModelRunner:
    """
    NCCL init → 构建模型 → 加载权重 → warmup → 分配 KV Cache → 捕获 Graph → 多卡 IPC 设置
    """

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)   # 初始化分布式进程组，使用 NCCL 后端和 TCP 初始化方法
        torch.cuda.set_device(rank)

        # 保存默认数据类型，然后设置为模型指定的数据类型和 CUDA 设备
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.torch_dtype)
        torch.set_default_device("cuda")
        
        # 创建 Qwen3 模型实例并加载预训练权重
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        
        # 初始化采样器，执行模型预热，并分配 KV 缓存
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        
        # 如果self.enforce_eager = False，则捕获 CUDA 图以优化推理性能
        if not self.enforce_eager:
            self.capture_cudagraph()
        
        # 恢复默认设备和数据类型
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        # 多进程模式，主进程创建共享内存，其他进程连接到共享内存并进入事件循环
        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()


    def exit(self):
        if self.world_size > 1:
            # When one process no longer needs access to a shared memory block that might still be
            # needed by other processes, the close() method should be called.
            self.shm.close()
            dist.barrier()

            # When a shared memory block is no longer needed by any process, 
            # the unlink() method should be called to ensure proper cleanup.
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()


    def loop(self):
        """
        其他rank > 0 通过循环调用loop函数读取SharedMemory，在读取到请求数据seqs后启动执行
        它持续监听共享内存中的方法调用请求，实现主从进程间的同步执行

        在分布式推理中，主进程（rank=0）负责协调和分发任务
        从机进程需要被动等待主进程的指令，而不是主动执行
        通过循环监听，确保所有进程执行相同的操作序列，保持状态同步
        """
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break


    def read_shm(self):
        """
        从共享内存中读取 主进程 写入的方法调用数据
        """
        assert self.world_size > 1 and self.rank > 0
        
        self.event.wait()   # 阻塞等待主进程发出信号
        n = int.from_bytes(self.shm.buf[0:4], "little")   # 读取前4字节获取数据长度 n
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])   # 从偏移4开始读取 n 字节的数据并反序列化
        
        self.event.clear()   # 重置事件状态，准备下一次通信
        return method_name, args


    def write_shm(self, method_name, *args):
        """
        主进程 向共享内存写入方法调用数据并通知所有从机
        
        存储数据长度：由于pickle序列化的数据长度是可变的，需要先知道要读取多少字节
        固定头部：前4字节作为固定长度的头部，后面跟随变长的实际数据

        x86/x64架构默认：现代CPU（Intel/AMD）都使用小端字节序, int.to_bytes() 和 int.from_bytes() 默认使用小端序
        假设要传输 ["run", [seq1, seq2]]
        
        共享内存布局：
        [0-3]:  0x1A 0x00 0x00 0x00  (长度26，小端序)
        [4-29]: pickle序列化后的数据
        """
        assert self.world_size > 1 and self.rank == 0

        data = pickle.dumps([method_name, *args])   # 序列化方法名和参数
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little") # 将数据长度 n 写入前4字节
        
        self.shm.buf[4:n+4] = data   # 将实际数据写入后续位置
        
        for event in self.event:
            event.set()   # 触发所有从机的事件，通知它们可以读取数据


    def call(self, method_name, *args):
        """
        统一的方法调用接口，自动处理分布式场景下的广播逻辑

        主进程：先广播到共享内存，再本地执行
        从机进程：直接本地执行（数据已通过 read_shm 获取）
        """
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)   # self.method_name
        
        return method(*args)


    def warmup_model(self):
        """
        warmup 的作用是稳定显存峰值。用”最坏情况”的输入跑一次，让 PyTorch 完成所有的内存分配和编译
        """
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)   # max_model_len 模型支持的最大上下文 e.g. 4096
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        self.run(seqs, True)
        torch.cuda.empty_cache()
    

    def allocate_kv_cache(self):
        """
        为模型分配KV缓存:
        模型加载完成后，框架需要计算出能够开辟的最大blocks数量，以便分配KV缓存。
        这个函数会根据GPU的总显存、当前已使用的显存、历史峰值显存使用量以及每个block所需的显存大小来计算出最大blocks数量，并分配相应大小的KV缓存。
        然后将KV缓存分配给模型中每一层的对应模块，以供后续生成过程中使用。
        """
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]   # 历史峰值显存
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]  # 当前实际使用的显存
        
        num_kv_heads = hf_config.num_key_value_heads // self.world_size    # 每个并行进程负责的KV头数量
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        
        # 每块占用的字节数
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize
        
        # 可用显存 = 总量 × 利用率 - 已用 - (峰值 - 当前)
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0

        # 创建KV缓存张量, 连续的大张量，包含了所有层、所有blocks的KV缓存
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        
        # 将缓存绑定到模型各层, 每层的 Attention 模块持有这个大张量对应层的切片
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):   # 检查当前模块是否具有KV缓存属性, 这通常是在注意力层（如Attention类）中预先定义的属性, 只有真正的注意力层才会通过这个检查
                module.k_cache = self.kv_cache[0, layer_id]   # 形状是：(num_kvcache_blocks, block_size, num_kv_heads, head_dim) 包含了当前层所有blocks的K缓存, 缓存的token数量为 num_kvcache_blocks * block_size
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1


    def prepare_block_tables(self, seqs: list[Sequence]):
        """
        核心作用是将不同长度的序列 block 表统一格式化为固定形状的张量，以便 GPU 高效处理

        使用 -1 填充：block IDs 从 0 开始，-1 是无效值，在 attention 计算时，遇到 -1 可以跳过处理

        GPU 最擅长处理规则的、固定形状的数据。如果直接传递变长的 block_tables：
        无法创建统一的二维张量
        CUDA kernel 需要复杂的边界检查
        内存访问模式不规则，影响性能

        block_tables 是一个二维张量，每行是一个序列的物理块列表，需要 pad 到相同长度：
        """
        max_len = max(len(seq.block_table) for seq in seqs)   # 找出所有序列中 block_table 的最大长度，作为统一的填充目标
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]   # 将每个序列的 block_table 用 -1 填充到相同长度 max_len
        
        # non_blocking: If True and the source is in pinned memory, the copy will be asynchronous with respect to the host. 
        # pin_memory=True 避免 CPU 内存分页; cuda(non_blocking=True) 不阻塞主线程，允许 CPU 继续准备其他数据, 与计算操作重叠，提高整体吞吐量
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        
        return block_tables


    def prepare_prefill(self, seqs: list[Sequence]):
        """
        核心目标是为预填充（prefill）阶段准备所有必要的输入数据和上下文信息，特别支持前缀缓存（prefix caching） 优化
        
        在 LLM 推理中，经常会有多个请求共享相同的 prompt 前缀（如系统提示词）。前缀缓存允许：
        只计算一次共享前缀的 KV 缓存
        后续请求直接复用已缓存的 KV 状态
        显著减少重复计算，提高吞吐量

        由于使用了分页 KV 缓存，每个序列的 token 可能分布在不同的 blocks 中，需要精确的内存映射

        现代注意力实现（如 FlashAttention）需要特定的数据格式：
        cu_seqlens：累积序列长度，用于处理变长序列的批处理
        连续的 token ID 和位置信息


        Prefill 阶段要处理多个变长序列。
        Flash Attention 的 varlen 接口需要把所有序列的 token 拼成一个长向量，然后用累计长度数组来区分边界。
        """
        input_ids = []          # 存储实际要处理的 token IDs
        positions = []          # 对应的token IDs位置
        cu_seqlens_q = [0]      # 查询序列的累积长度（用于 attention Q） 记录了每个序列在扁平化数据中的结束位置， 用于告诉 CUDA kernel 如何从连续的内存中分割出各个序列
        cu_seqlens_k = [0]      # 键序列的累积长度（用于 attention K/V）
        max_seqlen_q = 0        # 最大查询序列长度
        max_seqlen_k = 0        # 最大键序列长度  
        slot_mapping = []       # KV 缓存中的具体位置映射
        block_tables = None     # block 表（仅当前缀缓存时需要）

        for seq in seqs:
            seqlen = len(seq)
            input_ids.extend(seq[seq.num_cached_tokens:])   # 只处理未缓存的新 token，避免重复计算, block_manager.py 中allocate计算，seq 中的 num_cached_tokens 是顺序的，一旦某个块未命中，后续所有块都按未命中处理。这是因为链式哈希的性质，前面不一样，后面即使 token 相同，哈希值也不同。
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            
            seqlen_q = seqlen - seq.num_cached_tokens   # 需要计算注意力的新 token 数量:  Q 长度：只包含新 token，因为只有新 token 需要生成新的 Q 向量
            seqlen_k = seqlen   # 总 token 数量（包括缓存的）: K 长度：包含所有 token，因为注意力需要完整的上下文
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            
            # 构造 slot_mapping：只包含要写入的槽位
            if not seq.block_table:    # warmup 时没有 block_table
                continue
            
            for i in range(seq.num_cached_blocks, seq.num_blocks):   # 跳过已缓存的 blocks：从 seq.num_cached_blocks 开始
                start = seq.block_table[i] * self.block_size   # 精确计算每个 token 的缓存位置  block_id × block_size
                
                # 完整 block：block_id * block_size 到 (block_id + 1) * block_size
                if i != seq.num_blocks - 1:
                    end = start + self.block_size
                else:   # 最后一个不完整 block：只计算实际使用的 token 数量
                    end = start + seq.last_block_num_tokens 
                
                # slot_mapping 是一个一维数组，存储的是本步要写入 KV Cache 的物理槽位索引
                # 物理槽位 = block_id × block_size + offset_in_block
                slot_mapping.extend(list(range(start, end)))
        
        # 当 Prefix Cache 命中时，序列的一部分 token 已经有 KV Cache 了，不需要重新计算。所以 Query 只包含未缓存的部分，而 Key 包含完整序列（缓存的部分从 Cache 读取）
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache   如果 K 序列总长度 > Q 序列总长度，说明存在前缀缓存；K = Q 所有tokens都是新的，都需要计算Q、K、V, Q长度 = K长度 = 序列总长度
            block_tables = self.prepare_block_tables(seqs)   # K的上下文比Q要长 → 说明有部分K/V来自缓存, 缓存的K/V存储在Paged KV Cache中 → 需要知道具体存储位置, 用于访问已缓存的 KV 数据。 这时需要构造 block_tables，让 Attention 知道去哪里读取缓存的 KV
        
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        
        return input_ids, positions


    def prepare_decode(self, seqs: list[Sequence]):
        """
        函数专门处理解码（decode）阶段，即每次只生成一个新token的推理过程。与预填充阶段处理多个token不同，解码阶段的特点是：

        输入极小：每个序列只输入1个token
        上下文极大：需要访问完整的KV缓存历史
        实时性要求高：需要快速响应，延迟敏感

        预填充：处理整个prompt，计算量大但频率低
        解码：每次只处理1个token，但需要频繁调用，对延迟极其敏感

        在分页缓存中，每个新token都需要：知道存储到哪个具体的slot位置，访问完整的上下文历史进行注意力计算

        虽然每个序列只生成1个token，但可以批量处理多个序列，提高GPU利用率


        Decode 阶段每个序列只有一个 token 输入：
        """
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []

        # 对每个序列 seq 收集四个关键信息：
        for seq in seqs:
            input_ids.append(seq.last_token)   # 序列的最后一个token（即当前要处理的输入），在自回归生成中，这就是上一步生成的token
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))   # 完整的上下文长度，用于注意力mask和FlashAttention，决定了每个序列需要关注多少历史token，包括最后一个token本身
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
            """
            Decode 的 slot_mapping 每个序列只有一个元素，就是新 token 的 KV 要写入的位置。
            slot_mapping 计算逻辑：

            seq.block_table[-1]：最后一个block的ID
            self.block_size：每个block能存储的token数量
            seq.last_block_num_tokens：最后一个block中实际使用的token数量
            - 1：转换为0-based索引
            举例说明： 假设 block_size = 4，某个序列的block_table = [10, 15, 20]

            总共使用了3个blocks
            前2个blocks完全填满：2 × 4 = 8 tokens
            最后一个block (ID=20) 使用了3个tokens
            总序列长度 = 8 + 3 = 11 tokens
            新token应该存储在：block 20 的第4个位置（索引3）
            slot_mapping = 20 × 4 + 4 - 1 = 80 + 3 = 83
            这意味着新token的K/V向量将存储在KV缓存张量的第83个位置。
            """
        
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions
    """
    为什么解码阶段总是需要block_tables？

    因为在解码阶段：
    每个序列都需要访问完整的KV缓存历史
    注意力计算需要知道所有历史token存储在哪些blocks中
    即使没有前缀缓存，也需要block_tables来定位完整的上下文
    这与预填充阶段不同，预填充阶段只有存在前缀缓存时才需要block_tables。
    
    """


    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures


    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        """
        函数的核心目标是根据不同的推理场景选择最优的执行路径：
        直接执行模式：适用于预填充、大批次或强制eager模式; 
        CUDA Graph重放模式：适用于小批次解码，提供极致性能

        CUDA Graph是什么？
        将一系列CUDA操作记录为静态图
        重放时跳过CPU调度开销，直接在GPU上执行
        可以减少50-80%的kernel launch延迟
        CUDA Graph的限制：

        要求完全静态的操作序列
        输入张量形状必须固定
        不适合变长序列的预填充阶段
        批次大小变化时需要不同的graph

        阶段	批次大小	序列长度	  执行频率	  适合模式
        预填充	中等(1-32)	长(几十-几百)	低	      直接执行
        解码	小(1-16)	固定(1)	      极高	      CUDA Graph

        IF
            is_prefill：预填充阶段

            序列长度变化大，无法使用静态graph
            计算密集，CUDA Graph收益不大
            self.enforce_eager：强制eager模式

            调试时禁用优化
            某些特殊硬件可能不支持CUDA Graph
            input_ids.size(0) > 512：大批次

            大批次本身就有很好的GPU利用率
            CUDA Graph的启动优势被计算时间掩盖
            避免维护过多不同批次大小的graphs.
        ELSE
            
        
        """
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)   # 当前批次大小
            context = get_context()  # 包含slot_mapping、context_lens、block_tables等解码所需信息
            
            # 选择合适的CUDA Graph：找到大于等于当前批次大小的最小预编译graph
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            
            graph_vars = self.graph_vars

            # 只填充实际使用的前bs个位置
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
           
            # 填充值初始化：用-1和0填充未使用的位置
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            
            # block_tables是二维张量 (batch_size, max_blocks_per_seq) 需要同时处理批次维度和blocks维度的复制
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])


    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        # 准备输入
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        
        # 执行模型
        logits = self.run_model(input_ids, positions, is_prefill)
        
        # 采样（只在 rank 0
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        
        reset_context()
        
        return token_ids


    @torch.inference_mode()   # 使用推理模式，禁用梯度计算，减少内存开销和提高性能。
    def capture_cudagraph(self):
        """
        CUDA Graph 的原理是把一系列 CUDA kernel 调用”录制”下来，之后可以一次性重放，省去每次的 launch 开销。
        对于 Decode 阶段这种计算量小但调用频繁的场景特别有效。
        https://www.zhihu.com/question/7987565201/answer/2012589977544991690
        """
        config = self.config
        hf_config = config.hf_config

        max_bs = min(self.config.max_num_seqs, 512)   # 设置最大批次大小为配置值和512的较小值，避免创建过大的graphs导致内存浪费
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size   # 计算单个序列可能需要的最大blocks数量（向上取整）
        

        """
        CUDA Graph要求内存地址固定
        避免每次推理时的内存分配开销
        这些张量将作为graph的输入/输出缓冲区 

        staging 张量：Graph 要求输入输出张量的地址不变。所以预分配固定大小的张量，每次把实际数据拷贝进去。
        """
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        

        # 小批次(1-8)：精细粒度，减少padding浪费
        # 批次1：单请求场景
        # 批次2,4,8：常见的小批量场景
        # 大批次(16+)：16的步长，平衡内存利用率和graph数量
        # batch size 列表：[1, 2, 4, 8, 16, 32, ...]。运行时选择第一个 >= 实际 bs 的图
        # 比如实际 bs=5 会用 bs=8 的图，浪费一点计算但避免了太多图。
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None
        
        # 大批次graph可以重用小批次的内存池
        # 确保内存对齐和最佳的内存复用
        # 从大到小捕获，这样大图先分配显存，小图可以复用。graph_pool 让多个图共享同一块显存
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()   # 创建新的CUDA Graph对象。

            # 设置解码上下文，传递当前批次大小对应的张量切片
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            
            # warmup的作用：
            # 触发所有必要的CUDA kernel编译
            # 确保后续capture时不会因为lazy initialization而失败
            # 建立正确的内存依赖关系
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup 捕获前先跑一次，让 PyTorch 完成编译和显存分配。
            
            # 核心capture过程：

            # 在graph上下文中执行模型前向传播
            # PyTorch自动记录所有的CUDA操作序列
            # self.graph_pool：共享内存池，多个graphs可以复用相同内存
            with torch.cuda.graph(graph, self.graph_pool):
                # 在此上下文中执行的所有 CUDA 操作都会被捕获
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            
            # 将编译好的graph存储在字典中，按批次大小索引。
            self.graphs[bs] = graph
            torch.cuda.synchronize()   # 确保graph编译完成，避免异步操作导致的问题。
            reset_context()   # 清理当前上下文，为下一个批次大小的编译做准备。

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )

        # 为什么保存整个大张量？

        # 在 run_model 中，只需要复制实际数据到对应位置
        # 避免每次推理时重新分配内存
        # 支持任意小于等于max_bs的批次大小

        """
        1. 内存效率最大化
        共享内存池减少内存占用
        预分配避免运行时内存分配
        合理的分桶策略平衡内存和性能
        2. 兼容性保证
        warmup确保所有kernel正确初始化
        synchronize保证编译完成
        reset_context避免上下文污染
        3. 性能优化
        倒序编译优化内存布局
        精细的批次分桶减少padding
        推理模式减少不必要的计算
        4. 实用性考虑
        512的上限防止内存爆炸
        int32 vs int64的合理选择
        支持变长序列的上下文管理
        
        eager是指在AI模型计算中，算子或操作以即时执行的方式运行，不预先编译成图结构，而是每执行一步就直接调用GPU内核处理数据。
        https://www.zhihu.com/question/7987565201/answer/2012589977544991690 介绍 CUDA GRAPH
        """
