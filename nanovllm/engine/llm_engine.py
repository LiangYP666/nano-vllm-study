import atexit   # 用于注册程序退出时需要执行的清理函数。
from dataclasses import fields   # 用于获取数据类的所有字段信息。
from time import perf_counter    # 高精度计时器 perf_counter，用于性能测量。
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner

"""
LLM Engine（LLM引擎）是推理框架的核心模块，它会创建一个Scheduler实例和至少一个Model Runner实例。
其主要逻辑封装在generate函数中，数据在各模块之间通过参数传递。执行步骤如下:

接收到用户请求后，通过tokenizer将prompt编码为token ids，并为每个请求创建一个Sequence实例。
调用step函数触发调度器执行，调度器将待执行的请求数据传递给Model Runner。若存在多个Model Runner，数据仅传输给rank 0的Model Runner。
在Model Runner中完成模型的前向计算，获得生成的token ids。
将token ids解码为字符串并返回给用户，同时调度器释放相应资源。


"""
class LLMEngine:
    """
     LLMEngine 类，它是整个推理引擎的核心，负责管理请求、调度序列、与模型运行器通信以及生成输出
    """

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}   # 获取 Config 数据类的所有字段名
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}   # 过滤出有效的配置参数（只保留 Config 类中存在的字段）
        config = Config(model, **config_kwargs)
        
        # 初始化进程列表和事件列表，用于多进程通信。
        self.ps = []
        self.events = []

        # 获取多进程上下文，使用 "spawn" 启动方法（在 Unix 系统上更安全）。
        ctx = mp.get_context("spawn")
        
        # 为张量并行创建工作进程（除了主进程 rank 0）
        for i in range(1, config.tensor_parallel_size):
            
            # 每个进程都有一个同步事件用于通信
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))   # if TP > 1，则创建多个ModelRunner
            process.start()   # 启动进程并保存引用
            self.ps.append(process)
            self.events.append(event)
        
        # 创建主进程的模型运行器（rank 0），并传入所有子进程的事件用于同步
        self.model_runner = ModelRunner(config, 0, self.events)
        
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        
        atexit.register(self.exit)   # 注册退出清理函数


    def exit(self):
        self.model_runner.call("exit")   # 通知其他ModelRunner退出
        del self.model_runner   # 删除 ModelRunner 引用
        for p in self.ps:
            p.join()   # 等待所有子进程结束


    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        """
        添加新的推理请求：

        如果prompt是字符串，先编码为 token ID 列表
        创建序列对象
        添加到调度器中
        """
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)


    def step(self):
        """
        从调度器获取当前步骤要处理的序列 和 是否为预填充阶段。
        """
        seqs, is_prefill = self.scheduler.schedule()
        token_ids = self.model_runner.call("run", seqs, is_prefill)   # 执行推理，获取生成的 token IDs
        
        self.scheduler.postprocess(seqs, token_ids)   # 调度器后处理：更新序列状态，检查是否完成等。
        
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]   # 收集已完成的序列输出
        
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)   # 预填充阶段：总 token 数（正数）  解码阶段：序列数（负数，用于区分阶段）
        
        return outputs, num_tokens


    def is_finished(self):
        return self.scheduler.is_finished()   # 检查是否所有序列都已完成


    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        """
        主要的生成接口，支持批量推理
        """
        
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)   # 如果采样参数是单个对象，复制为列表以匹配提示数量
        
        # 批量添加所有请求到调度器
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)   
        
        # 初始化输出字典和吞吐量变量。
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        
        # 主推理循环，直到所有序列完成。
        while not self.is_finished():
            t = perf_counter()
            
            output, num_tokens = self.step()
            
            if use_tqdm:
                
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)   # 预填充阶段显示预填充吞吐量
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)   # 解码阶段显示解码吞吐量
                
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            
            # 收集已完成序列的输出，并更新进度条。
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        
        # 按序列 ID 排序输出，并将 token IDs 解码为文本
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        
        if use_tqdm:
            pbar.close()
        
        return outputs
