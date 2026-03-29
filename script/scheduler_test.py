import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'nanovllm'))

from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


def test_scheduler_schedule_logic():
    """测试schedule函数的运行逻辑"""
    
    # 创建配置对象，使用您指定的参数
    config = Config(
        model="/home/lyp/workspace/nano-vllm/huggingface/Qwen3-0.6B",  # 使用项目中的模型路径
        max_num_seqs=2,
        max_num_batched_tokens=10,
        kvcache_block_size=4,  # 每个块4个token
        num_kvcache_blocks=5   # 总共5个块
    )
    
    # 创建调度器
    scheduler = Scheduler(config)
    
    # 创建测试序列
    seq1 = Sequence([1, 2, 3, 4, 5, 6])  # prompt长度为6
    seq2 = Sequence([7, 8, 9])           # prompt长度为3  
    seq3 = Sequence([10, 11, 12, 13, 14]) # prompt长度为5
    
    # 添加到等待队列
    scheduler.add(seq1)
    scheduler.add(seq2)
    scheduler.add(seq3)
    
    print("=== 初始状态 ===")
    print(f"Waiting queue: {[len(seq) for seq in scheduler.waiting]}")
    print(f"Running queue: {[len(seq) for seq in scheduler.running]}")
    print(f"Free blocks: {len(scheduler.block_manager.free_block_ids)}")
    print()
    
    # 第一轮调度 (Prefill阶段)
    print("=== 第一轮调度 ===")
    scheduled_seqs_1, is_prefill_1 = scheduler.schedule()
    print(f"调度结果: {[(seq.seq_id, len(seq)) for seq in scheduled_seqs_1]}, is_prefill={is_prefill_1}")
    print(f"Waiting queue: {[len(seq) for seq in scheduler.waiting]}")
    print(f"Running queue: {[len(seq) for seq in scheduler.running]}")
    print(f"Free blocks: {len(scheduler.block_manager.free_block_ids)}")
    print(f"Used blocks: {len(scheduler.block_manager.used_block_ids)}")
    print()
    
    # 模拟模型生成token并调用postprocess
    print("=== 模拟第一轮生成结果 ===")
    generated_tokens_1 = [15, 16]  # 假设生成的token
    scheduler.postprocess(scheduled_seqs_1, generated_tokens_1)
    print(f"Seq1 after generation: {len(seq1)} tokens = {seq1.token_ids}")
    print(f"Seq2 after generation: {len(seq2)} tokens = {seq2.token_ids}")
    print(f"Waiting queue: {[len(seq) for seq in scheduler.waiting]}")
    print(f"Running queue: {[len(seq) for seq in scheduler.running]}")
    print()
    
    # 第二轮调度 (Decode阶段)
    print("=== 第二轮调度 ===")
    scheduled_seqs_2, is_prefill_2 = scheduler.schedule()
    print(f"调度结果: {[(seq.seq_id, len(seq)) for seq in scheduled_seqs_2]}, is_prefill={is_prefill_2}")
    print(f"Waiting queue: {[len(seq) for seq in scheduler.waiting]}")
    print(f"Running queue: {[len(seq) for seq in scheduler.running]}")
    print(f"Free blocks: {len(scheduler.block_manager.free_block_ids)}")
    print()
    
    # 模拟第二轮生成token
    print("=== 模拟第二轮生成结果 ===")
    generated_tokens_2 = [17, 18]
    scheduler.postprocess(scheduled_seqs_2, generated_tokens_2)
    print(f"Seq1 after generation: {len(seq1)} tokens = {seq1.token_ids}")
    print(f"Seq2 after generation: {len(seq2)} tokens = {seq2.token_ids}")
    print()
    
    # 第三轮调度 (可能包含抢占)
    print("=== 第三轮调度 ===")
    scheduled_seqs_3, is_prefill_3 = scheduler.schedule()
    print(f"调度结果: {[(seq.seq_id, len(seq)) for seq in scheduled_seqs_3]}, is_prefill={is_prefill_3}")
    print(f"Waiting queue: {[len(seq) for seq in scheduler.waiting]}")
    print(f"Running queue: {[len(seq) for seq in scheduler.running]}")
    print(f"Free blocks: {len(scheduler.block_manager.free_block_ids)}")
    print()
    
    # 验证关键断言
    assert len(scheduled_seqs_1) == 2, f"第一轮应该调度2个序列，实际调度了{len(scheduled_seqs_1)}"
    assert is_prefill_1 == True, "第一轮应该是prefill阶段"
    assert len(scheduler.waiting) == 1, f"第一轮后waiting队列应该有1个序列，实际有{len(scheduler.waiting)}"
    assert len(scheduler.running) == 2, f"第一轮后running队列应该有2个序列，实际有{len(scheduler.running)}"
    
    assert is_prefill_2 == False, "第二轮应该是decode阶段"
    assert len(scheduled_seqs_2) == 2, f"第二轮应该调度2个序列，实际调度了{len(scheduled_seqs_2)}"
    
    print("✅ 所有测试通过！")


def test_block_allocation_details():
    """测试块分配的详细逻辑"""
    config = Config(
        model="/home/lyp/workspace/nano-vllm/huggingface/Qwen3-0.6B",
        max_num_seqs=2,
        max_num_batched_tokens=10,
        kvcache_block_size=4,
        num_kvcache_blocks=5
    )
    
    scheduler = Scheduler(config)
    seq1 = Sequence([1, 2, 3, 4, 5, 6])
    
    print("=== 块分配详细测试 ===")
    print(f"Seq1 length: {len(seq1)}")
    print(f"Seq1 num_blocks needed: {seq1.num_blocks}")  # ceil(6/4) = 2
    print(f"Can allocate: {scheduler.block_manager.can_allocate(seq1)}")
    
    scheduler.add(seq1)
    scheduled, is_prefill = scheduler.schedule()
    
    print(f"After allocation:")
    print(f"Seq1 block_table: {seq1.block_table}")
    print(f"Seq1 num_cached_tokens: {seq1.num_cached_tokens}")
    print(f"Free blocks: {len(scheduler.block_manager.free_block_ids)}")
    print(f"Used blocks: {len(scheduler.block_manager.used_block_ids)}")
    
    assert len(seq1.block_table) == 2, f"Seq1应该分配2个块，实际分配了{len(seq1.block_table)}"
    assert seq1.num_cached_tokens == 0, f"新序列不应该有缓存token，实际有{seq1.num_cached_tokens}"


if __name__ == "__main__":
    print("开始测试Scheduler的schedule函数逻辑...\n")
    test_scheduler_schedule_logic()
    print("\n" + "="*50 + "\n")
    test_block_allocation_details()
    print("\n所有测试完成！")