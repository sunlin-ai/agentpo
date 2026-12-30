# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The main entry point to run the PPO algorithm
"""

# =====================================================================================
# 【文件总览】fsdp_workers.py —— AgentPO 训练的"GPU 工人（Worker）定义"
# -------------------------------------------------------------------------------------
# 本文件定义了在 Ray 集群里真正占着 GPU 干活的工人类，基本是 verl 框架同名文件的改造副本。
# AgentPO 的核心思想：固定多智能体拓扑下，用 RL（GRPO/DAPO）训练一个专职"协作者(Collaborator)"
# 模型，与固定的外部"执行者(Actor)"大模型（OpenAI 兼容 API）配合解数学题。
# 被训练的那个协作者模型，就加载在本文件的 worker 里。
#
# 【谁在用这个文件】
#   1) main_dapo.py（训练入口）：把这里的 ActorRolloutRefWorker / CriticWorker / RewardModelWorker
#      映射到 Role.ActorRollout、Role.RefPolicy 等角色，用 ray.remote() 在每张 GPU 上各拉起一个进程；
#   2) dapo_ray_trainer.py 的 fit() 训练主循环：通过"WorkerGroup"代理对象像 RPC 一样远程调用
#      本文件里的 generate_sequences / compute_log_prob / compute_ref_log_prob / update_actor 等方法。
#
# 【单控制器(single controller)模式】训练主循环所在的 driver 进程自己不算 GPU 数值，它是"指挥官"：
# 把命令+数据派发给出各 GPU 上的 worker；每个 worker 跑同一份代码，只处理分给自己的那部分数据。
# 方法上的 @register(dispatch_mode=...) 装饰器就是向框架声明"指挥官该如何派发/收集数据"：
#   - Dispatch.ONE_TO_ALL：同样的参数原样广播给所有 worker（初始化、存取 checkpoint 这类
#     "人人都做同一件事"的操作），不切分数据，返回值只取一份；
#   - Dispatch.DP_COMPUTE_PROTO：把 DataProto 数据包按 batch 维切成 N 份（N=数据并行 worker 数），
#     每个 worker 算自己那份，返回时框架自动把结果拼接回完整 batch（生成、算 log_prob、更新都靠它）；
#   - Dispatch.DIRECT_ROLLOUT_METHOD：不切数据，把方法名+参数直接透传给推理引擎（仅文件末尾异步 worker 用）。
#
# 【本文件的四个 Worker 类】
#   - ActorRolloutRefWorker：最核心，actor(训练策略)/rollout(采样生成)/ref(参考模型) 三角色可合一；
#   - CriticWorker：价值网络 worker（PPO 算法才需要），AgentPO 用 GRPO/DAPO，默认用不到；
#   - RewardModelWorker：神经网络奖励模型 worker，AgentPO 默认用规则判分的 AgentPORewardManager，
#     所以默认也用不到；
#   - AsyncActorRolloutRefWorker：异步 rollout 变体（vLLM server 模式），默认同步训练不用它。
#
# 【常见概念速查（大白话版）】
#   - FSDP：把模型参数/梯度/优化器状态"切碎"分到多张 GPU 上存（类似 ZeRO-3），算到哪一层才
#     临时凑齐那一层的完整参数，算完立刻散掉，大幅省显存；
#   - offload：把暂时不用的参数/优化器状态从显存挪到 CPU 内存"寄存"，要用时再挪回 GPU。
#     本项目显存要 training 和 vLLM 推理轮流用，所以各计算方法的开头/结尾都有 load/offload 成对出现；
#   - device mesh（设备网格）：把 GPU 组织成逻辑网格，声明哪些卡一组做分片、哪些组之间做数据并行；
#   - Ulysses 序列并行：一条样本太长一张卡放不下时，把序列切成几段放到不同 GPU 上算注意力；
#   - 混合精度：前向/反向用 bf16（省一半显存、算得快），关键的梯度归约用 fp32 保数值稳定；
#   - DataProto：verl 的统一数据包（张量 batch + 非张量 + meta_info 元数据），driver 与 worker 之间传的就是它。
# =====================================================================================

import logging
import os
import warnings
from typing import Union

import psutil
import torch
import torch.distributed
from codetiming import Timer
from omegaconf import DictConfig, open_dict
from torch.distributed.device_mesh import init_device_mesh

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.models.transformers.monkey_patch import apply_monkey_patch
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.flops_counter import FlopsCounter
from verl.utils.fs import copy_to_local
# FSDP 工具箱：把模型包成分片模型、决定按什么粒度切（wrap policy）、
# 以及参数/优化器在 GPU<->CPU 之间搬运的函数（load_fsdp_model_to_gpu / offload_fsdp_model_to_cpu 等）
from verl.utils.fsdp_utils import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    apply_fsdp2,
    fsdp2_load_full_state_dict,
    fsdp_version,
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    init_fn,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
)
from verl.utils.import_utils import import_external_libs
from verl.utils.model import compute_position_id_with_mask
from verl.workers.sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager

# 模块级日志器；环境变量 VERL_LOGGING_LEVEL 可调日志级别（默认 WARN，比较安静）
logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def create_device_mesh(world_size, fsdp_size):
    """创建 FSDP 用的"设备网格"(device mesh)——告诉框架这些 GPU 怎么编组。

    大白话：world_size 是 GPU 总数；fsdp_size 指定"多少张卡组成一个小组、共同分片同一份模型参数"。
    - fsdp_size < 0 或 >= world_size：所有卡编成 1 维网格，全体一起分片模型（本项目最常见）；
    - 否则：编成 2 维网格 (ddp, fsdp)——每个 fsdp_size 张卡的小组内部分片模型，
      小组之间像数据并行那样各存一份完整副本（HYBRID_SHARD），适合超大集群减少跨机通信。
    网格建好后交给 FSDP，FSDP 就知道参数该切给谁。
    """
    if fsdp_size < 0 or fsdp_size >= world_size:
        device_mesh = init_device_mesh("cuda", mesh_shape=(world_size,), mesh_dim_names=["fsdp"])
    else:
        device_mesh = init_device_mesh("cuda", mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=["ddp", "fsdp"])
    return device_mesh


def get_sharding_strategy(device_mesh):
    """根据设备网格的维数选 FSDP 分片策略。

    - 1 维网格（所有卡一组）-> FULL_SHARD：参数/梯度/优化器状态全部切开分到所有卡（最省显存）；
    - 2 维网格 (ddp, fsdp) -> HYBRID_SHARD：组内全分片、组间整份复制，通信量和显存的折中。
    """
    from torch.distributed.fsdp import ShardingStrategy

    if device_mesh.ndim == 1:
        sharding_strategy = ShardingStrategy.FULL_SHARD
    elif device_mesh.ndim == 2:
        sharding_strategy = ShardingStrategy.HYBRID_SHARD
    else:
        raise NotImplementedError(f"Get device mesh ndim={device_mesh.ndim}, but only support 1 or 2")
    return sharding_strategy


# ---------------------------------------------------------------------------------
# 【核心 Worker】ActorRolloutRefWorker：actor(训练)/rollout(生成)/ref(参考) 三角色可合一的 Ray 工人。
# AgentPO 中它承载被训练的"协作者(Collaborator)"模型：
#   - rollout 角色：用 vLLM 推理引擎快速生成 rollout（采样协作者输出）；
#   - actor 角色：用 FSDP 包着的训练模型重算 old_log_probs、执行 GRPO/DAPO(PPO 系) 参数更新；
#   - ref 角色：持有一份冻结的初始模型，算参考 log prob（KL 约束用）。
# 同一个类按 role 参数实例化成不同角色的 worker（见 main_dapo.py 的 role_worker_mapping）：
#   - Role.ActorRollout -> role="actor_rollout"：训练+生成的主 worker 组（trainer 里的 actor_rollout_wg）；
#   - Role.RefPolicy    -> role="ref"：独立的参考模型 worker 组（trainer 里的 ref_policy_wg，
#                          仅当开了 KL——use_kl_in_reward / use_kl_loss——才会创建）。
# 生命周期：main_dapo.py 拉起 worker 进程 -> ONE_TO_ALL 广播调 init_model() 建模型/优化器/推理引擎
# -> 训练循环每一步按 DP_COMPUTE_PROTO 派发调用下面各个计算方法。
# ---------------------------------------------------------------------------------
class ActorRolloutRefWorker(Worker):
    """
    This worker can be instantiated as a standalone actor or a standalone rollout or a standalone reference policy
    or a hybrid engine based on the config.rollout
    """

    def __init__(self, config: DictConfig, role: str):
        """构造函数：每个 GPU worker 进程被 Ray 拉起时执行一次（此时还不建模型）。

        做的事：初始化 torch.distributed 进程组（让多张卡互相"找到对方"）、创建 FSDP 设备网格
        和 Ulysses 序列并行网格、解析自己的角色、读 offload 开关、把配置里的"全局 batch size"
        换算成"每张卡上的 batch size"。真正建模型等重活放在 init_model() 里做。

        参数:
            config: actor_rollout_ref 整段配置（含 actor/rollout/ref 三个子段）；
            role: 本 worker 角色，["actor","rollout","ref","actor_rollout","actor_rollout_ref"] 之一。
        """
        super().__init__()
        self.config = config
        import torch.distributed

        # 初始化分布式进程组：backend "cpu:gloo,cuda:nccl" 意为 CPU 上的通信用 gloo、GPU 间用 nccl。
        # 环境变量 RANK/WORLD_SIZE 由 Ray 注入，表示"我是第几号卡"和"一共几张卡"。
        if not torch.distributed.is_initialized():
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            torch.distributed.init_process_group(backend="cpu:gloo,cuda:nccl", rank=rank, world_size=world_size)

        # 【FSDP 设备网格】决定这些 GPU 怎么编组分片模型参数（详见文件开头 create_device_mesh 的说明）
        # build device mesh for FSDP
        world_size = torch.distributed.get_world_size()
        # TODO(sgm): support FSDP hybrid shard for larger model
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=self.config.actor.fsdp_config.fsdp_size)

        # 【Ulysses 序列并行网格】一条样本太长一张卡放不下时，把序列切成 sp_size 段，
        # sp 维上的多张卡各算一段（注意力层内部交换信息）；dp 维上不同的卡处理不同的样本。
        # 默认 ulysses_sequence_parallel_size=1 即不开序列并行，此时网格为 None、管理器直通。
        # build device mesh for Ulysses Sequence Parallel
        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.actor.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh("cuda", mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # 角色决定这个 worker "身兼几职"：AgentPO 主 worker 组是 "actor_rollout"（又训练又生成，
        # 即混合引擎 hybrid engine）；独立参考模型 worker 组是 "ref"（只做前向）。
        # 下面三个布尔开关供后续方法判断"我该不该干某件事"。
        self.role = role
        assert self.role in ["actor", "rollout", "ref", "actor_rollout", "actor_rollout_ref"]

        self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]

        # 【offload 开关】param_offload=空闲时把模型参数挪去 CPU 内存寄存；
        # optimizer_offload=空闲时把优化器状态（Adam 的一阶/二阶动量，体积约为参数的 2 倍）也挪去 CPU。
        # 目的：把显存腾给 vLLM 推理。这两个标志决定了后面每个计算方法开头的 load（挪回 GPU）
        # 和结尾的 offload（挪回 CPU）是否执行。
        self._is_offload_param = False
        self._is_offload_optimizer = False
        if self._is_actor:
            self._is_offload_param = self.config.actor.fsdp_config.get("param_offload", False)
            self._is_offload_optimizer = self.config.actor.fsdp_config.get("optimizer_offload", False)
        elif self._is_ref:
            # TODO: it seems that manual offload is slowly than FSDP offload
            self._is_offload_param = self.config.ref.fsdp_config.get("param_offload", False)

        # 【batch size 归一化】配置里的 ppo_mini_batch_size 是"全局值"（所有卡加起来一次更新的量）。
        # 这里先乘 rollout.n：每条 prompt 会采样 n 条回答，训练条目实际膨胀 n 倍；
        # 再除以数据并行 worker 数（= 网格大小 / 序列并行度），得到"每张卡每步"的量。
        # micro batch 是更小的粒度：mini batch 显存装不下，切成若干 micro batch 逐个前向、梯度累积。
        # normalize config
        if self._is_actor:
            self.config.actor.ppo_mini_batch_size *= self.config.rollout.n
            self.config.actor.ppo_mini_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            assert self.config.actor.ppo_mini_batch_size > 0, f"ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than 0 after normalization"
            # micro bsz
            if self.config.actor.ppo_micro_batch_size is not None:
                self.config.actor.ppo_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
                self.config.actor.ppo_micro_batch_size_per_gpu = self.config.actor.ppo_micro_batch_size

            if self.config.actor.ppo_micro_batch_size_per_gpu is not None:
                assert self.config.actor.ppo_mini_batch_size % self.config.actor.ppo_micro_batch_size_per_gpu == 0, f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be divisible by ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"
                assert self.config.actor.ppo_mini_batch_size // self.config.actor.ppo_micro_batch_size_per_gpu > 0, f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"

        # normalize rollout config
        if self._is_rollout and self.config.rollout.log_prob_micro_batch_size is not None:
            self.config.rollout.log_prob_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            self.config.rollout.log_prob_micro_batch_size_per_gpu = self.config.rollout.log_prob_micro_batch_size
        # normalize ref config
        if self._is_ref and self.config.ref.log_prob_micro_batch_size is not None:
            self.config.ref.log_prob_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            self.config.ref.log_prob_micro_batch_size_per_gpu = self.config.ref.log_prob_micro_batch_size

    def _build_model_optimizer(
        self,
        model_path,
        fsdp_config,
        optim_config,
        override_model_config,
        use_remove_padding=False,
        use_fused_kernels=False,
        enable_gradient_checkpointing=False,
        trust_remote_code=False,
        use_liger=False,
        role="actor",
    ):
        """构建 HF 模型 + FSDP 包装 + 优化器 + 学习率调度器（actor 和 ref 各调一次）。

        调用者：init_model()。role="actor" 时建训练模型并配 AdamW 优化器和 LR 调度器；
        role="ref" 时只建前向用的冻结模型（无优化器，且强制 CPU offload 省显存）。
        主要步骤：
          1) 把模型权重拷到本地 -> 加载 tokenizer/processor；
          2) from_pretrained 加载完整模型（actor 必须 fp32 创建，否则优化器主权重精度不对）；
          3) 打加速补丁：remove_padding（去 pad 拼接计算）、Liger 融合算子、flash-attn、Ulysses 序列并行；
          4) 配置混合精度(bf16 计算/fp32 归约)与 wrap 策略，包成 FSDP1 或 FSDP2 分片模型；
          5) actor 角色再建 AdamW + warmup 学习率调度器。
        返回: (FSDP 模型, 优化器, lr 调度器, 模型 config)；ref 角色时后三者为 None。
        """
        from torch import optim
        from torch.distributed.fsdp import CPUOffload, MixedPrecision
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForVision2Seq

        from verl.utils.model import get_generation_config, print_model_size, update_model_config
        from verl.utils.torch_dtypes import PrecisionType

        assert role in ["actor", "ref"]

        log_gpu_memory_usage(f"Before init {role} from HF AutoModel", logger=logger)
        # 模型路径可能是 HF hub 名称或远端存储（hdfs/s3）路径，copy_to_local 统一缓存到本地磁盘
        local_path = copy_to_local(model_path)

        # note that we have to create model in fp32. Otherwise, the optimizer is in bf16, which is incorrect
        # TODO(zhangchi.usc1992): 1. support create from random initialized model. 2. Support init with FSDP directly
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        self.processor = hf_processor(local_path, trust_remote_code=trust_remote_code)

        # 训练模型(actor)默认用 fp32 创建：优化器保存的"主权重"必须高精度，否则参数更新会丢精度；
        # ref 只做前向，直接 bf16 省一半显存。也可在 fsdp_config.model_dtype 显式指定。
        torch_dtype = fsdp_config.get("model_dtype", None)
        if torch_dtype is None:
            torch_dtype = torch.float32 if self._is_actor else torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(torch_dtype)

        # override model kwargs
        actor_model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=trust_remote_code)

        self.generation_config = get_generation_config(local_path, trust_remote_code=trust_remote_code)

        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_model_config)
        update_model_config(actor_model_config, override_config_kwargs=override_config_kwargs)
        if self.rank == 0:
            print(f"Model config after override: {actor_model_config}")

        # NOTE(fix me): tie_word_embedding causes meta_tensor init to hang
        init_context = get_init_weight_context_manager(use_meta_tensor=not actor_model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if type(actor_model_config) in AutoModelForVision2Seq._model_mapping.keys():
                actor_module_class = AutoModelForVision2Seq
            else:
                actor_module_class = AutoModelForCausalLM

            actor_module = actor_module_class.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=actor_model_config,
                attn_implementation="flash_attention_2",
                trust_remote_code=trust_remote_code,
            )

            # Apply Liger kernel to the model if use_liger is set to True
            if use_liger:
                from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance

                _apply_liger_kernel_to_instance(model=actor_module)

            apply_monkey_patch(
                model=actor_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
                use_fused_kernels=use_fused_kernels,
            )

            # some parameters may not in torch_dtype. TODO(zhangchi.usc1992) remove this after we switch to fsdp2
            actor_module.to(torch_dtype)

            if enable_gradient_checkpointing:
                actor_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        torch.distributed.barrier()

        if self.rank == 0:
            print_model_size(actor_module)

        log_gpu_memory_usage(f"After init {role} from HF AutoModel", logger=logger)

        # We wrap FSDP for rollout as well
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        # 【混合精度】param_dtype=bf16：前向/反向计算用低精度（省显存、快一倍）；
        # reduce_dtype=fp32：多卡梯度求和用高精度，避免累积误差；buffer_dtype=fp32：统计量缓冲区。
        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        # wrap 策略决定"哪些层打包成一个 FSDP 分片单元"：通常每个 Transformer 层打包成一个单元，
        # 前向算到哪层才临时聚合哪层的完整参数，算完立刻散掉——这是 FSDP 省显存的关键机制。
        auto_wrap_policy = get_fsdp_wrap_policy(module=actor_module, config=fsdp_config.get("wrap_policy", None))

        if self._is_rollout and self.config.rollout.name == "hf":
            # TODO(zhangchi.usc1992, shengguangming) fix me. Current, auto_wrap_policy causes HFRollout to hang in Gemma
            auto_wrap_policy = None

        print(f"wrap_policy: {auto_wrap_policy}")

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # TODO: add transformer policy
        # We force reference policy to use CPUOffload to save memory.
        # We force turn off CPUOffload for actor because it causes incorrect results when using grad accumulation
        # ref 模型强制开 FSDP 自带 CPUOffload（参数常驻 CPU 内存，前向时临时搬上 GPU）——它用得少，
        # 让位给 actor；actor 不能开这个：梯度累积时 FSDP CPUOffload 会导致错误结果（verl 上游注释）。
        cpu_offload = None if role == "actor" else CPUOffload(offload_params=True)
        # 两代 FSDP API："fsdp"=FSDP1（用 FSDP(...) 类包装）；"fsdp2"=新的 fully_shard 接口
        # （按参数逐个分片、支持更细的 offload 策略）。本项目配置默认走 fsdp(FSDP1)。
        fsdp_strategy = self.config.actor.strategy
        if fsdp_strategy == "fsdp":
            actor_module_fsdp = FSDP(
                actor_module,
                cpu_offload=cpu_offload,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=torch.cuda.current_device(),
                sharding_strategy=sharding_strategy,  # zero3
                mixed_precision=mixed_precision,
                sync_module_states=True,
                device_mesh=self.device_mesh,
                forward_prefetch=False,
            )
        elif fsdp_strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True)
            if role == "actor" and fsdp_config.offload_policy:
                cpu_offload = CPUOffloadPolicy(pin_memory=True)
                self._is_offload_param = False
                self._is_offload_optimizer = False
            else:
                cpu_offload = None if role == "actor" else CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": cpu_offload,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
            }
            full_state = actor_module.state_dict()
            apply_fsdp2(actor_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(actor_module, full_state, fsdp_mesh, cpu_offload)
            actor_module_fsdp = actor_module
        else:
            raise NotImplementedError(f"not implement {fsdp_strategy}")

        log_gpu_memory_usage(f"After {role} FSDP init", logger=logger)

        # TODO: add more optimizer args into config
        # 只有 actor 需要优化器：AdamW + 带 warmup 的学习率调度器（constant 恒定 / cosine 余弦退火）。
        # ref 角色 optim_config=None，直接跳过返回 (模型, None, None, config)。
        if role == "actor" and optim_config is not None:
            from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

            actor_optimizer = optim.AdamW(
                actor_module_fsdp.parameters(),
                lr=optim_config.lr,
                betas=optim_config.get("betas", (0.9, 0.999)),
                weight_decay=optim_config.get("weight_decay", 1e-2),
            )

            total_steps = optim_config.get("total_training_steps", 0)
            num_warmup_steps = int(optim_config.get("lr_warmup_steps", -1))
            warmup_style = optim_config.get("warmup_style", "constant")
            min_lr_ratio = optim_config.get("min_lr_ratio", 0.0)
            num_cycles = optim_config.get("num_cycles", 0.5)
            if num_warmup_steps < 0:
                num_warmup_steps_ratio = optim_config.get("lr_warmup_steps_ratio", 0.0)
                num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

            print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

            if warmup_style == "constant":
                actor_lr_scheduler = get_constant_schedule_with_warmup(optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps)
            elif warmup_style == "cosine":
                actor_lr_scheduler = get_cosine_schedule_with_warmup(optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps, min_lr_ratio=min_lr_ratio, num_cycles=num_cycles)
            else:
                raise NotImplementedError(f"Warmup style {warmup_style} is not supported")

            log_gpu_memory_usage(f"After {role} optimizer init", logger=logger)
        else:
            actor_optimizer = None
            actor_lr_scheduler = None

        return actor_module_fsdp, actor_optimizer, actor_lr_scheduler, actor_model_config

    def _build_rollout(self, trust_remote_code=False):
        """构建"采样生成"用的推理引擎(rollout)和配套的权重同步管理器(sharding manager)。

        调用者：init_model()（当本 worker 带 rollout 角色时）。推理引擎支持 hf / vllm / sglang
        （由 config.rollout.name 决定），AgentPO 实际用的是 vLLM——它有 PagedAttention、
        连续批处理等生成加速技术，比 HF 原生 generate 快一个量级。
        两个返回物的分工：
          - rollout：负责批量生成文本；
          - rollout_sharding_manager：负责"训练态<->推理态"切换。生成前把 FSDP 分片着的
            最新训练权重聚合并同步进 vLLM 引擎、腾出训练显存；生成结束后再恢复原状。
        注意：推理用的设备网格（dp x infer_tp 张量并行）和训练用的 FSDP 网格是两套划分，
        同一批 GPU 在不同阶段按不同方式"分工"，这就是混合引擎(hybrid engine)的精髓。
        """
        from torch.distributed.device_mesh import init_device_mesh

        # TODO(sgm): support FSDP hybrid shard for larger model
        # 【推理设备网格】infer_tp=张量并行度：一份模型横切到几张卡上；dp=数据并行组数。
        # 例如 8 卡、infer_tp=2：起 4 个 vLLM 实例，每个实例用 2 张卡合力装一份模型。
        infer_tp = self.config.rollout.tensor_model_parallel_size
        dp = self.world_size // infer_tp
        assert self.world_size % infer_tp == 0, f"rollout world_size: {self.world_size} is not divisible by infer_tp: {infer_tp}"
        rollout_device_mesh = init_device_mesh("cuda", mesh_shape=(dp, infer_tp), mesh_dim_names=["dp", "infer_tp"])
        rollout_name = self.config.rollout.name
        if rollout_name == "hf":
            from verl.workers.rollout import HFRollout
            from verl.workers.sharding_manager.base import BaseShardingManager

            rollout = HFRollout(module=self.actor_module_fsdp, config=self.config.rollout)
            rollout_sharding_manager = BaseShardingManager()
            # TODO: a sharding manager that do nothing?

        # vLLM 分支（AgentPO 实际使用的推理引擎）：customized=verl 自己魔改的旧接口；
        # spmd=新版标准模式（每个 worker 进程内嵌一个 vLLM 分片），本项目走 spmd。
        elif rollout_name == "vllm":
            from verl.workers.rollout.vllm_rollout import vllm_mode, vLLMRollout
            from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager

            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
            local_path = copy_to_local(self.config.model.path)
            if vllm_mode == "customized":
                rollout = vLLMRollout(
                    actor_module=self.actor_module_fsdp,
                    config=self.config.rollout,
                    tokenizer=self.tokenizer,
                    model_hf_config=self.actor_model_config,
                    trust_remote_code=trust_remote_code,
                )
            elif vllm_mode == "spmd":
                from verl.workers.rollout.vllm_rollout import vLLMAsyncRollout

                vllm_rollout_cls = vLLMRollout if self.config.rollout.mode == "sync" else vLLMAsyncRollout
                rollout = vllm_rollout_cls(
                    model_path=local_path,
                    config=self.config.rollout,
                    tokenizer=self.tokenizer,
                    model_hf_config=self.actor_model_config,
                    device_mesh=rollout_device_mesh,
                    trust_remote_code=trust_remote_code,
                )
            else:
                raise NotImplementedError("vllm_mode must be 'customized' or 'spmd'")

            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)
            if torch.distributed.get_world_size() == 1:
                self.config.rollout.load_format = "dummy_hf"
            # sharding manager 是"训练权重(FSDP 分片) <-> 推理权重(vLLM 副本)"之间的搬运/同步开关：
            # generate_sequences 里的 with 块每次进入时同步最新权重进 vLLM 并腾显存，退出时恢复。
            rollout_sharding_manager = FSDPVLLMShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout.inference_engine,
                model_config=self.actor_model_config,
                full_params="hf" in self.config.rollout.load_format,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        elif rollout_name == "sglang":
            from verl.workers.rollout.sglang_rollout import SGLangRollout

            # NOTE(linjunrong): Due to recent fp8 support in SGLang. Now importing any symbol relate to
            # SGLang's model_runner would check CUDA device capability. However, due to verl's setting,
            # the main process of ray can not find any CUDA device, which would potentially lead to:
            # "RuntimeError: No CUDA GPUs are available".
            # For this reason, sharding_manager.__init__ should not import FSDPSGLangShardingManager and
            # we import it here use the abs path.
            # check: https://github.com/sgl-project/sglang/blob/00f42707eaddfc2c0528e5b1e0094025c640b7a0/python/sglang/srt/layers/quantization/fp8_utils.py#L76
            from verl.workers.sharding_manager.fsdp_sglang import FSDPSGLangShardingManager

            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
            local_path = copy_to_local(self.config.model.path)
            rollout = SGLangRollout(
                actor_module=local_path,
                config=self.config.rollout,
                tokenizer=self.tokenizer,
                model_hf_config=self.actor_model_config,
                trust_remote_code=trust_remote_code,
            )
            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)

            if torch.distributed.get_world_size() == 1:
                self.config.rollout.load_format = "dummy_hf"
            rollout_sharding_manager = FSDPSGLangShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout.inference_engine,
                model_config=self.actor_model_config,
                full_params="hf" in self.config.rollout.load_format,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        elif rollout_name == "sglang_async":
            from verl.workers.rollout.sglang_rollout import AsyncSGLangRollout
            from verl.workers.sharding_manager.fsdp_sglang import FSDPAsyncSGLangShardingManager

            local_path = copy_to_local(self.config.model.path)
            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=None)
            rollout = AsyncSGLangRollout(
                actor_module=local_path,
                config=self.config.rollout,
                tokenizer=self.tokenizer,
                model_hf_config=self.actor_model_config,
                trust_remote_code=trust_remote_code,
            )
            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=None)

            if torch.distributed.get_world_size() == 1:
                self.config.rollout.load_format = "dummy_hf"
            rollout_sharding_manager = FSDPAsyncSGLangShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout._engine,
                model_config=self.actor_model_config,
                full_params="hf" in self.config.rollout.load_format,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
            )
            log_gpu_memory_usage("After building sharding manager", logger=None)

        else:
            raise NotImplementedError(f"Rollout name: {self.config.rollout.name} is not supported")

        return rollout, rollout_sharding_manager

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """一键建好本 worker 需要的全部家当。@register(ONE_TO_ALL)：driver 对所有 worker 广播调用。

        调用者：main_dapo.py 创建 WorkerGroup 之后、训练循环开始之前，调用一次
        actor_rollout_wg.init_model()（ref 组同理）。按角色选择性构建：
          - actor/rollout 角色：建 FSDP 训练模型+优化器（_build_model_optimizer），
            建完立刻按开关把参数/优化器 offload 到 CPU，给 vLLM 腾显存；
          - rollout 角色：再建 vLLM 推理引擎（_build_rollout）；
          - actor 角色：包装 DataParallelPPOActor——update_policy/compute_log_prob 的真正实现在 dp_actor.py；
          - ref 角色：再建一份同结构的冻结模型（无优化器、强制 CPU offload）；
          - 最后建 FLOPs 计数器（统计 MFU 硬件利用率）和 checkpoint 管理器。
        此方法执行完，worker 就绪，训练循环才开始派发计算任务。
        """
        from .dp_actor import DataParallelPPOActor

        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))

        from omegaconf import OmegaConf

        override_model_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))

        use_remove_padding = self.config.model.get("use_remove_padding", False)
        use_fused_kernels = self.config.model.get("use_fused_kernels", False)

        # actor 与 rollout 共用同一个 FSDP 模型（混合引擎）：训练时它是训练模型，
        # 生成时把它的最新权重同步进 vLLM。所以模型只需要建这一份。
        if self._is_actor or self._is_rollout:
            # we need the model for actor and rollout
            if self._is_actor:
                optim_config = self.config.actor.optim
                fsdp_config = self.config.actor.fsdp_config
            else:
                optim_config = None
                fsdp_config = OmegaConf.create()
            (
                self.actor_module_fsdp,
                self.actor_optimizer,
                self.actor_lr_scheduler,
                self.actor_model_config,
            ) = self._build_model_optimizer(
                model_path=self.config.model.path,
                fsdp_config=fsdp_config,
                optim_config=optim_config,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                enable_gradient_checkpointing=self.config.model.get("enable_gradient_checkpointing", False),
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="actor",
            )

            # get the original unwrapped module
            if fsdp_version(self.actor_module_fsdp) == 1:
                self.actor_module = self.actor_module_fsdp._fsdp_wrapped_module

            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.actor_module_fsdp)
                log_gpu_memory_usage("After offload actor model during init", logger=logger)

            if self._is_offload_optimizer:
                offload_fsdp_optimizer(optimizer=self.actor_optimizer)
                log_gpu_memory_usage("After offload actor optimizer during init", logger=logger)
        # load from checkpoint
        if self._is_actor:
            OmegaConf.set_struct(self.config.actor, True)
            with open_dict(self.config.actor):
                self.config.actor.use_remove_padding = use_remove_padding
                self.config.actor.use_fused_kernels = use_fused_kernels
            self.actor = DataParallelPPOActor(config=self.config.actor, actor_module=self.actor_module_fsdp, actor_optimizer=self.actor_optimizer)

        if self._is_rollout:
            self.rollout, self.rollout_sharding_manager = self._build_rollout(trust_remote_code=self.config.model.get("trust_remote_code", False))

        # 参考模型是"另一份"结构相同但权重全程冻结的模型（不建优化器、FSDP 强制 CPU offload），
        # 它是训练起点的快照，用来算 ref_log_prob 做 KL 锚点，防止策略在 RL 中跑偏太远。
        if self._is_ref:
            self.ref_module_fsdp = self._build_model_optimizer(
                model_path=self.config.model.path,
                fsdp_config=self.config.ref.fsdp_config,
                optim_config=None,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="ref",
            )[0]
            OmegaConf.set_struct(self.config.ref, True)
            with open_dict(self.config.ref):
                self.config.ref.use_remove_padding = use_remove_padding
                self.config.ref.use_fused_kernels = use_fused_kernels
            self.ref_policy = DataParallelPPOActor(config=self.config.ref, actor_module=self.ref_module_fsdp)

        # 只有 actor 建：FlopsCounter 用于估算 MFU（模型算力利用率）指标；
        # FSDPCheckpointManager 负责按分片保存/加载 模型+优化器+调度器+tokenizer。
        if self._is_actor:
            self.flops_counter = FlopsCounter(self.actor_model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=self.actor.actor_optimizer,
                lr_scheduler=self.actor_lr_scheduler,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                checkpoint_contents=self.config.actor.checkpoint.contents,
            )

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data: DataProto):
        """执行一轮 PPO/GRPO 参数更新——AgentPO 中就是更新"协作者"模型的核心步骤。

        调用者：dapo_ray_trainer.fit() 训练循环，在"生成 rollout -> 算奖励 -> 算旧/参考 log_prob
        -> 算优势"全部就绪之后调用 actor_rollout_wg.update_actor(batch)。
        @register(DP_COMPUTE_PROTO)：driver 把整个 batch 按条数切成 N 份发给 N 个 worker，
        各 worker 独立算梯度，FSDP 在反向传播时自动跨卡同步梯度，等效于全局大 batch 更新。
        流程：把 offload 的参数/优化器搬回 GPU -> DataParallelPPOActor.update_policy()
        做若干 mini-batch 梯度下降（含重要性采样比率裁剪、KL、熵等损失项，实现在 dp_actor.py）
        -> 记录 MFU/显存/学习率指标并步进 lr 调度器 -> 参数/优化器再 offload 回 CPU 腾显存。
        """
        # Support all hardwares
        data = data.to(torch.cuda.current_device())

        # 【load：offload 机制的前半段】训练前把之前寄存在 CPU 内存的参数和优化器状态搬回 GPU。
        # 每个计算类方法都是"开头 load -> 中间计算 -> 结尾 offload"的三段式，显存即借即还。
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.actor_optimizer, device_id=torch.cuda.current_device())

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            # perform training
            with Timer(name="update_policy", logger=None) as timer:
                metrics = self.actor.update_policy(data=data)
            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu/actor"] = estimated_flops * self.config.actor.ppo_epochs / promised_flops / self.world_size
            metrics["perf/max_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / (1024**3)
            metrics["perf/max_memory_reserved_gb"] = torch.cuda.max_memory_reserved() / (1024**3)
            metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024**3)

            # 记录本次更新用的学习率到指标，然后让调度器前进一步（warmup 爬升或余弦衰减）
            lr = self.actor_lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr
            self.actor_lr_scheduler.step()

            # TODO: here, we should return all metrics
            output = DataProto(meta_info={"metrics": metrics})

            output = self.ulysses_sharding_manager.postprocess_data(data=output)
            output = output.to("cpu")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during update_actor", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.actor_optimizer)
            log_gpu_memory_usage("After offload actor optimizer during update_actor", logger=logger)

        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        """用 vLLM 推理引擎批量生成 rollout（采样输出）——训练循环每一步的起点。

        调用者：dapo_ray_trainer.fit() 里的 actor_rollout_wg.generate_sequences(gen_batch)，
        每个训练步开头调用（验证阶段 _validate 也会调）。AgentPO 中生成的是"协作者"的输出
        （提示/计划等），随后由 reward_fn 把它拼给外部执行者 LLM 解题并打分。
        @register(DP_COMPUTE_PROTO)：driver 把 prompts 按 batch 维切给各 worker（实际按 vLLM 的
        dp 组分发），各组独立采样生成，返回结果自动拼接。
        流程：附上 eos/pad 元信息 -> 进入 rollout_sharding_manager（把最新训练权重同步进 vLLM、
        offload 训练参数腾显存）-> 生成 -> 退出 with 块恢复训练态 -> 结果搬回 CPU、清显存缓存。
        """
        # Support all hardwares
        prompts = prompts.to(torch.cuda.current_device())

        assert self._is_rollout

        # 告诉生成引擎：哪个 token 是"结束符"(eos，生成到它就停)、哪个是"填充符"(pad)
        meta_info = {
            "eos_token_id": self.generation_config.eos_token_id if self.generation_config is not None else self.tokenizer.eos_token_id,
            "pad_token_id": self.generation_config.pad_token_id if self.generation_config is not None else self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)
        # 进入上下文 = "训练态切换成推理态"：聚合 FSDP 分片的最新权重写入 vLLM 引擎，
        # 同时把训练参数/优化器 offload，腾出显存给 vLLM 的 KV cache；退出 with 块自动反向恢复。
        with self.rollout_sharding_manager:
            log_gpu_memory_usage("After entering rollout sharding manager", logger=logger)

            prompts = self.rollout_sharding_manager.preprocess_data(prompts)

            if self.config.rollout.name == "sglang_async":
                from verl.workers.rollout.sglang_rollout import AsyncSGLangRollout

                if isinstance(self.rollout, AsyncSGLangRollout) and hasattr(self.rollout, "_tool_schemas") and len(self.rollout._tool_schemas) > 0:
                    output = self.rollout.generate_sequences_with_tools(prompts=prompts)
                else:
                    output = self.rollout.generate_sequences(prompts=prompts)
            else:
                output = self.rollout.generate_sequences(prompts=prompts)
            log_gpu_memory_usage("After rollout generation", logger=logger)

            output = self.rollout_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # 生成完毕：结果张量搬回 CPU（driver 要收集），并释放 vLLM 占的 KV cache 显存，
        # 给接下来的 log_prob 重算和参数更新腾地方。
        # clear kv cache
        torch.cuda.empty_cache()
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_prob(self, data: DataProto):
        """用"训练引擎"(FSDP 模型)重算生成文本中每个 token 的对数概率 old_log_probs 和熵。

        调用者：训练循环里 actor_rollout_wg.compute_log_prob(batch)，紧跟在 generate_sequences 之后。
        为什么要"重算"：生成是 vLLM 干的，而 vLLM（推理引擎）与 FSDP（训练引擎）的前向存在
        微小数值差异；PPO 的重要性采样比率 ratio = exp(new_logp - old_logp) 要求 old_logp 必须
        严格出自训练引擎口径，否则比率失真、训练不稳。所以这里用同一份 FSDP 模型再前向一遍
        （只前向、不反更）。@register(DP_COMPUTE_PROTO)：数据按 batch 切分到各 worker。
        只需把参数 load 回 GPU（无梯度、不需要优化器），算完再 offload 回去。
        """
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        # Support all hardwares
        data = data.to(torch.cuda.current_device())
        # 往 meta_info 里塞前向参数：micro_batch_size/max_token_len 控制一次前向塞多少数据（防 OOM，
        # use_dynamic_bsz 开启时按 token 总数动态组批）；temperature 必须与生成时一致，
        # 否则算出的 log_prob 与采样分布口径不符。
        # we should always recompute old_log_probs when it is HybridEngine
        data.meta_info["micro_batch_size"] = self.config.rollout.log_prob_micro_batch_size_per_gpu
        data.meta_info["max_token_len"] = self.config.rollout.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.rollout.log_prob_use_dynamic_bsz
        data.meta_info["temperature"] = self.config.rollout.temperature
        # perform recompute log_prob
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            output, entropys = self.actor.compute_log_prob(data=data, calculate_entropy=True)
            output = DataProto.from_dict(
                tensors={"old_log_probs": output, "entropys": entropys},
                meta_info={"temperature": self.config.rollout.temperature},
            )
            output = self.ulysses_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        # FSDP1 的细节：前向结束后主动把根模块的参数重新分片(reshard)，
        # 防止聚合后的完整参数继续赖在显存里（官方文档建议的做法）。
        if self.world_size > 1 and fsdp_version(self.actor.actor_module) == 1:
            self.actor.actor_module._handle.reshard(True)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during compute_log_prob", logger=logger)

        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_prob(self, data: DataProto):
        """用冻结的参考模型计算参考对数概率 ref_log_prob（KL 约束的锚点）。

        调用者：训练循环里 ref_policy_wg.compute_ref_log_prob(batch)，且仅当配置开启 KL
        （use_kl_in_reward 或 use_kl_loss）时才会创建 ref worker 组并调用。
        参考模型是训练开始时协作者模型的快照，权重永不更新；KL 惩罚/损失用它防止策略
        在 RL 中偏离初始分布太远。计算逻辑与 compute_log_prob 相同（只前向），但用的是
        self.ref_policy/ref_module_fsdp，且 ref 模型参数常驻 CPU（FSDP CPUOffload 自动搬运）。
        """
        assert self._is_ref

        # Support all hardwares
        data = data.to(torch.cuda.current_device())

        micro_batch_size = self.config.ref.log_prob_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["temperature"] = self.config.rollout.temperature
        data.meta_info["max_token_len"] = self.config.ref.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.ref.log_prob_use_dynamic_bsz
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            output, _ = self.ref_policy.compute_log_prob(data=data, calculate_entropy=False)
            output = DataProto.from_dict(tensors={"ref_log_prob": output})
            output = self.ulysses_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.ref_policy.actor_module) == 1:
            self.ref_policy.actor_module._handle.reshard(True)

        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        """保存 checkpoint（模型/优化器/调度器状态，按 FSDP 分片各存各的）。

        调用者：训练循环每隔 save_freq 步及训练结束时调 actor_rollout_wg.save_checkpoint(...)。
        @register(ONE_TO_ALL) 广播：不切数据，每个 worker 保存自己手里那片分片权重。
        若参数此前 offload 在 CPU，先搬回 GPU（checkpoint 管理器需要），存完再搬回去。
        """
        # only support save and load ckpt for actor
        assert self._is_actor
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        self.checkpoint_manager.save_checkpoint(local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        """从 checkpoint 目录恢复模型与优化器状态（断点续训时由 trainer 广播调用）。

        ONE_TO_ALL 广播：每个 worker 加载属于自己那片分片；同样遵循"先 load 回 GPU、
        加载完再 offload 回 CPU"的模式。
        """
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.actor_optimizer)


# ---------------------------------------------------------------------------------
# 【CriticWorker】价值网络(Critic) worker。PPO 算法用它估计"每个状态未来能拿多少回报"（价值），
# 再据此计算优势(advantage)指导策略更新。AgentPO 用的是 GRPO/DAPO：优势直接由"同一 prompt
# 采样多条回答、组内相对得分"估计出来，不需要价值网络，因此 trainer 默认不会创建这个
# worker 组（main_dapo.py 里 Role.Critic 的映射保留着，仅为兼容 PPO 模式）。
# ---------------------------------------------------------------------------------
class CriticWorker(Worker):
    """价值网络 worker：训练一个"预测未来回报"的打分头模型（GRPO/DAPO 模式下用不到）。

    结构与 ActorRolloutRefWorker 的 actor 部分高度相似：FSDP 分片 + 可选 CPU offload +
    Ulysses 序列并行。区别在于模型用 AutoModelForTokenClassification(num_labels=1)：
    在每个 token 位置输出一个标量"价值"，而不是预测下一个词。
    """

    def __init__(self, config):
        """构造函数：初始化进程组、FSDP/Ulysses 设备网格、offload 开关，并做每卡 batch size 换算。

        逻辑与 ActorRolloutRefWorker.__init__ 基本一致（见其注释），只是配置段换成 critic 自己的。
        """
        super().__init__()
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl")
        self.config = config

        # build device mesh for Ulysses Sequence Parallel
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.config.model.fsdp_config.fsdp_size
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh("cuda", mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # 【offload 开关】与 Actor 同理：空闲时把 critic 参数/优化器状态挪去 CPU 内存省显存
        # set FSDP offload params
        self._is_offload_param = self.config.model.fsdp_config.param_offload
        self._is_offload_optimizer = self.config.model.fsdp_config.optimizer_offload

        # 【batch size 换算】与 Actor 相同的全局值->每卡值逻辑：先乘采样条数 rollout_n，再除以卡数
        # normalize config
        self.config.ppo_mini_batch_size *= self.config.rollout_n
        self.config.ppo_mini_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
        if self.config.ppo_micro_batch_size is not None:
            self.config.ppo_micro_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            self.config.forward_micro_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            self.config.ppo_micro_batch_size_per_gpu = self.config.ppo_micro_batch_size
            self.config.forward_micro_batch_size_per_gpu = self.config.forward_micro_batch_size

        if self.config.ppo_micro_batch_size_per_gpu is not None:
            assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size_per_gpu == 0, f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be divisible by ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"
            assert self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu > 0, f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be larger than ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"

    def _build_critic_model_optimizer(self, config):
        """构建 Critic 模型（Transformer 主干 + 标量价值头）+ FSDP 包装 + AdamW + 学习率调度器。

        流程与 Actor 的 _build_model_optimizer 几乎一致：加载预训练主干 -> 把输出头改成
        num_labels=1 的"回归打分头"（输出每个 token 的价值而非词表概率）-> 打加速补丁
        （remove_padding/flash-attn/Ulysses）-> FSDP 分片包装 -> 建 AdamW 和 warmup 调度器。
        注意两点：
          - Critic 的 tokenizer 可能和 Actor 不同，所以从 tokenizer_path 单独加载，
            但 bos/eos/pad 会强制覆盖成与 Actor 一致，保证两边数据对得上；
          - Critic 不开 FSDP CPUOffload（cpu_offload=None）：梯度累积时会算错（上游注释）。
        返回: (FSDP 化的 critic 模型, 优化器, lr 调度器)。
        """
        # the following line is necessary
        from torch import optim
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision

        from verl.utils.model import print_model_size
        from verl.utils.torch_dtypes import PrecisionType

        local_path = copy_to_local(config.model.path)
        # note that the tokenizer between actor and critic may be different. So override tokenizer info with actor info
        # using random initialized model from any architecture. May not be the same as Actor.

        tokenizer_path = copy_to_local(config.model.tokenizer_path)
        self.tokenizer = hf_tokenizer(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))
        self.processor = hf_processor(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))

        from omegaconf import OmegaConf

        override_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))
        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_config)
        if self.rank == 0:
            print(f"Critic overriding config {override_config_kwargs}")

        torch_dtype = self.config.model.fsdp_config.get("model_dtype", "fp32")
        torch_dtype = PrecisionType.to_dtype(torch_dtype)

        from transformers import AutoConfig, AutoModelForTokenClassification

        critic_model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=config.model.get("trust_remote_code", False))
        critic_model_config.num_labels = 1

        init_context = get_init_weight_context_manager(use_meta_tensor=not critic_model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            critic_model_config.classifier_dropout = 0.0
            critic_model_config.hidden_dropout = "0"
            critic_module = AutoModelForTokenClassification.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=critic_model_config,
                attn_implementation="flash_attention_2",
                trust_remote_code=config.model.get("trust_remote_code", False),
            )

            use_remove_padding = config.model.get("use_remove_padding", False)

            apply_monkey_patch(
                model=critic_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
            )

            # some parameters may not in torch_dtype
            critic_module.to(torch_dtype)

            if config.model.get("enable_gradient_checkpointing", False):
                critic_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if self.rank == 0:
            print_model_size(critic_module)

        self.critic_model_config = critic_model_config

        fsdp_config = self.config.model.fsdp_config
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(module=critic_module, config=self.config.model.fsdp_config.wrap_policy)

        log_gpu_memory_usage("Before critic FSDP", logger=None)

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # Note: We force turn off CPUOffload for critic because it causes incorrect results when using grad accumulation
        if config.strategy == "fsdp":
            critic_module = FSDP(
                critic_module,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=torch.cuda.current_device(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                forward_prefetch=False,
                device_mesh=self.device_mesh,
                cpu_offload=None,
            )
        elif config.strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True)
            offload_policy = None
            if fsdp_config.offload_policy:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": offload_policy,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
            }
            full_state = critic_module.state_dict()
            apply_fsdp2(critic_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(critic_module, full_state, fsdp_mesh, offload_policy)
        else:
            raise NotImplementedError(f"Unknown strategy {config.strategy}")

        log_gpu_memory_usage("After critic FSDP", logger=None)

        critic_optimizer = optim.AdamW(
            critic_module.parameters(),
            lr=config.optim.lr,
            betas=config.optim.get("betas", (0.9, 0.999)),
            weight_decay=config.optim.get("weight_decay", 1e-2),
        )

        total_steps = config.optim.get("total_training_steps", 0)
        num_warmup_steps = int(config.optim.get("lr_warmup_steps", -1))
        warmup_style = config.optim.get("warmup_style", "constant")
        if num_warmup_steps < 0:
            num_warmup_steps_ratio = config.optim.get("lr_warmup_steps_ratio", 0.0)
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

        if warmup_style == "constant":
            critic_lr_scheduler = get_constant_schedule_with_warmup(optimizer=critic_optimizer, num_warmup_steps=num_warmup_steps)
        elif warmup_style == "cosine":
            critic_lr_scheduler = get_cosine_schedule_with_warmup(optimizer=critic_optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps)
        else:
            raise NotImplementedError(f"Warmup style {warmup_style} is not supported")

        return critic_module, critic_optimizer, critic_lr_scheduler

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """建好 critic 模型/优化器、按开关 offload 到 CPU、包装训练器与 checkpoint 管理器。

        @register(ONE_TO_ALL)：driver 对所有 critic worker 广播调用一次（GRPO/DAPO 模式下
        根本不会创建 critic worker 组，此方法不会被执行）。
        DataParallelPPOCritic 是 compute_values/update_critic 的真正实现所在（verl 库里）。
        """
        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))

        from verl.workers.critic import DataParallelPPOCritic

        self.critic_module, self.critic_optimizer, self.critic_lr_scheduler = self._build_critic_model_optimizer(self.config)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
            log_gpu_memory_usage("After offload critic model during init", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)
            log_gpu_memory_usage("After offload critic optimizer during init", logger=logger)

        self.critic = DataParallelPPOCritic(config=self.config, critic_module=self.critic_module, critic_optimizer=self.critic_optimizer)

        self.flops_counter = FlopsCounter(self.critic_model_config)
        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.critic_module,
            optimizer=self.critic_optimizer,
            lr_scheduler=self.critic_lr_scheduler,
            processing_class=self.processor if self.processor is not None else self.tokenizer,
            checkpoint_contents=self.config.checkpoint.contents,
        )

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_values(self, data: DataProto):
        """前向计算 critic 对每个 token 的"价值"预测（只前向、不更新参数）。

        调用者：训练循环里 critic_wg.compute_values(batch)，仅 PPO 模式使用，
        算出的 values 用于 GAE 优势估计。@register(DP_COMPUTE_PROTO)：数据按 batch 维切分。
        流程同样是"load 参数回 GPU -> 前向 -> offload 回 CPU"。
        """
        # Support all hardwares
        data = data.to(torch.cuda.current_device())

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)
        micro_batch_size = self.config.forward_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["max_token_len"] = self.config.forward_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.use_dynamic_bsz
        # perform forward computation
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            values = self.critic.compute_values(data=data)
            output = DataProto.from_dict(tensors={"values": values})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        output = output.to("cpu")
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_critic(self, data: DataProto):
        """对 critic 做一轮参数更新：用价值函数损失把预测价值向实际回报回归。

        调用者：训练循环里 critic_wg.update_critic(batch)，仅 PPO 模式使用，通常紧挨着
        update_actor 之前执行。与 update_actor 相同的"load -> 更新 -> 记指标 -> offload"套路。
        """
        # Support all hardwares
        data = data.to(torch.cuda.current_device())
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.critic_optimizer, device_id=torch.cuda.current_device())

        # perform forward computation
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)

            with Timer(name="update_critic", logger=None) as timer:
                metrics = self.critic.update_critic(data=data)
            delta_time = timer.last

            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu/critic"] = estimated_flops * self.config.ppo_epochs / promised_flops / self.world_size

            self.critic_lr_scheduler.step()
            lr = self.critic_lr_scheduler.get_last_lr()[0]
            metrics["critic/lr"] = lr

            output = DataProto(batch=None, meta_info={"metrics": metrics})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        """保存 critic 的 checkpoint（ONE_TO_ALL 广播：每个 worker 保存自己的 FSDP 分片）。"""
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)

        self.checkpoint_manager.save_checkpoint(local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True):
        """恢复 critic 的 checkpoint（ONE_TO_ALL 广播；默认加载后删除本地缓存文件）。"""
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)

        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.critic_optimizer)


# ---------------------------------------------------------------------------------
# 【RewardModelWorker】"神经网络奖励模型(RM)"worker：加载一个打分模型，给"prompt+回答"输出
# 标量奖励分。AgentPO 默认用规则判分（reward_manager_agentpo.py 的 AgentPORewardManager，
# 直接核对数学题最终答案），只有配置 reward_model.enable=True 且走模型打分路线时，
# main_dapo.py 才会创建这个 worker 组（trainer 里的 rm_wg）。本项目默认配置下用不到它。
# ---------------------------------------------------------------------------------
# TODO(sgm): we may need to extract it to dp_reward_model.py
class RewardModelWorker(Worker):
    """
    Note that we only implement the reward model that is subclass of AutoModelForTokenClassification.
    """

    def __init__(self, config):
        """构造函数：进程组、FSDP/Ulysses 设备网格、每卡 micro batch 换算（与前面两个 worker 同套路）。

        RM 只做推理打分、不做训练，所以没有优化器，也没有 optimizer offload 开关。
        """
        super().__init__()
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl")
        self.config = config

        # build device mesh for Ulysses Sequence Parallel
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.config.model.fsdp_config.fsdp_size
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh("cuda", mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        self.use_remove_padding = self.config.model.get("use_remove_padding", False)

        # normalize config
        if self.config.micro_batch_size is not None:
            self.config.micro_batch_size //= torch.distributed.get_world_size()
            self.config.micro_batch_size_per_gpu = self.config.micro_batch_size

    def _build_model(self, config):
        """加载奖励模型（Transformer 主干 + 标量打分头）并用 FSDP 包装。

        几个特别之处：
          - num_labels=1：每个 token 位置输出一个分数，之后只取"最后一个有效 token"处的分数
            作为整条回答的奖励（见 _forward_micro_batch）；
          - 支持"换 tokenizer"：RM 与 Actor 用不同对话模板时，配置 model.input_tokenizer，
            打分前由 _switch_chat_template 把文本按 RM 的模板重新编码；
          - 强制 CPUOffload：RM 一个训练步只用一次，参数常驻 CPU 内存、用时才上 GPU，省显存；
          - bf16 加载权重：纯推理，没有"优化器主权重必须 fp32"的顾虑。
        """
        # the following line is necessary
        from torch.distributed.fsdp import CPUOffload
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers import AutoConfig, AutoModelForTokenClassification

        # download the checkpoint from hdfs
        local_path = copy_to_local(config.model.path)

        if self.config.model.input_tokenizer is None:
            self._do_switch_chat_template = False
        else:
            self._do_switch_chat_template = True
            input_tokenizer_local_path = copy_to_local(config.model.input_tokenizer)
            self.input_tokenizer = hf_tokenizer(input_tokenizer_local_path, trust_remote_code=config.model.get("trust_remote_code", False))
            self.tokenizer = hf_tokenizer(local_path, trust_remote_code=config.model.get("trust_remote_code", False))

        trust_remote_code = config.model.get("trust_remote_code", False)
        model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=trust_remote_code)
        model_config.num_labels = 1

        # note that we have to create model in fp32. Otherwise, the optimizer is in bf16, which is incorrect
        init_context = get_init_weight_context_manager(use_meta_tensor=not model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_config.classifier_dropout = 0.0
            reward_module = AutoModelForTokenClassification.from_pretrained(
                pretrained_model_name_or_path=local_path,
                config=model_config,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                trust_remote_code=trust_remote_code,
            )

            apply_monkey_patch(
                model=reward_module,
                use_remove_padding=config.model.get("use_remove_padding", False),
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
            )

            reward_module.to(torch.bfloat16)

        auto_wrap_policy = get_fsdp_wrap_policy(module=reward_module, config=self.config.model.fsdp_config)

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        if config.strategy == "fsdp":
            reward_module = FSDP(
                reward_module,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=torch.cuda.current_device(),
                sharding_strategy=sharding_strategy,  # zero3
                sync_module_states=True,
                cpu_offload=CPUOffload(offload_params=True),
                forward_prefetch=False,
                device_mesh=self.device_mesh,
            )
        elif config.strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            cpu_offload = CPUOffloadPolicy(pin_memory=True)
            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "offload_policy": cpu_offload,
                "reshard_after_forward": config.model.fsdp_config.reshard_after_forward,
            }
            full_state = reward_module.state_dict()
            apply_fsdp2(reward_module, fsdp_kwargs, config.model.fsdp_config)
            fsdp2_load_full_state_dict(reward_module, full_state, fsdp_mesh, cpu_offload)
        else:
            raise NotImplementedError(f"Unknown strategy: {config.strategy}")
        return reward_module

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """构建奖励模型。@register(ONE_TO_ALL)：所有 RM worker 收到相同广播、各自建模。"""
        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))
        self.reward_module = self._build_model(config=self.config)

    def _forward_micro_batch(self, micro_batch):
        """对一个 micro batch 前向，取出每条样本"最后一个有效 token"位置的 RM 分数。

        两条路径：
          - use_remove_padding=True（常用）：把 batch 里所有 pad token 抠掉，有效 token 拼成
            一条长序列一次性前向（省掉大量无效计算）；若开了 Ulysses 序列并行还要先补齐并切段、
            前向后跨卡聚合再还原；最后 pad 回 (batch, seqlen) 的矩形形状；
          - 否则直接按原始矩形 batch 前向。
        收尾：用 argmax(position_ids * attention_mask) 找到每条样本最后一个有效 token 的下标，
        取该位置的分数作为整条序列的奖励。全程 no_grad + bf16 autocast，纯推理不更新参数。
        返回: 形状 (micro_batch_size,) 的分数张量。
        """
        from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input

        from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]

            # 【remove padding 路径】unpad 抠掉填充 -> (可选)Ulysses 补齐切段 -> 一次前向 ->
            # (可选)跨卡聚合还原 -> pad 回矩形；else 分支则直接按原始矩形 batch 前向。
            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # pad and slice the inputs if sp > 1
                if self.ulysses_sequence_parallel_size > 1:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(input_ids_rmpad, position_ids_rmpad, sp_size=self.ulysses_sequence_parallel_size)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                output = self.reward_module(input_ids=input_ids_rmpad, attention_mask=None, position_ids=position_ids_rmpad, use_cache=False)  # prevent model thinks we are generating
                reward_rmpad = output.logits
                reward_rmpad = reward_rmpad.squeeze(0)  # (total_nnz)

                # gather output if sp > 1
                if self.ulysses_sequence_parallel_size > 1:
                    reward_rmpad = gather_outpus_and_unpad(reward_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size)

                # pad it back
                rm_score = pad_input(reward_rmpad, indices=indices, batch=batch_size, seqlen=seqlen).squeeze(-1)
            else:
                output = self.reward_module(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
                rm_score = output.logits  # (batch_size, seq_len, 1)
                rm_score = rm_score.squeeze(-1)

            # extract the result of the last valid token
            eos_mask_idx = torch.argmax(position_ids * attention_mask, dim=-1)  # (bsz,)
            rm_score = rm_score[torch.arange(batch_size), eos_mask_idx]
            return rm_score

    def _expand_to_token_level(self, data: DataProto, scores: torch.Tensor):
        """把"每条样本一个分数"摊开成 (batch, seqlen) 的 token 级奖励张量。

        RL 训练框架统一按 token_level_rewards 的格式处理奖励：整条序列的 RM 分数只放在
        最后一个有效 token（EOS）位置上，其余位置全为 0——语义是"答完这一整条才结算一次奖励"。
        最后切出 response 那一段长度返回，与 log_prob/advantage 张量对齐。
        """
        batch_size = data.batch.batch_size[0]
        # expand as token_level_reward
        attention_mask = data.batch["attention_mask"]
        position_ids = data.batch["position_ids"]
        response_length = data.batch["responses"].shape[-1]
        eos_mask_idx = torch.argmax(position_ids * attention_mask, dim=-1)  # (bsz,)
        token_level_scores = torch.zeros_like(attention_mask, dtype=scores.dtype)  # (bsz, seqlen)
        token_level_scores[torch.arange(batch_size), eos_mask_idx] = scores

        # select the response part
        token_level_scores = token_level_scores[:, -response_length:]

        return token_level_scores

    def _switch_chat_template(self, data: DataProto):
        """RM 与 Actor 的 tokenizer/对话模板不同时，按 RM 自己的模板把数据重新编码一遍。

        逐条处理：取原始对话(raw_prompt) + 本次生成的回答 -> 解码回文本 -> 拼成完整对话并套上
        RM 的 chat template -> 重新分词，右填充/按 max_length 截断（默认从右侧截）。
        返回: 含 input_ids/attention_mask/position_ids 的新 DataProto，供 RM 前向使用。
        """
        src_max_length = data.batch["attention_mask"].shape[-1]

        src_tokenizer = self.input_tokenizer
        target_tokenizer = self.tokenizer

        rm_input_ids = []
        rm_attention_mask = []

        for i in range(data.batch.batch_size[0]):
            # extract raw prompt
            if isinstance(data.non_tensor_batch["raw_prompt"][i], list):
                chat: list = data.non_tensor_batch["raw_prompt"][i]
            else:
                chat: list = data.non_tensor_batch["raw_prompt"][i].tolist()

            # extract response
            response_ids = data.batch["responses"][i]
            response_length = response_ids.shape[-1]
            valid_response_length = data.batch["attention_mask"][i][-response_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            response = src_tokenizer.decode(valid_response_ids)
            # remove bos and eos
            response = response.replace(src_tokenizer.eos_token, "")

            chat.append({"role": "assistant", "content": response})

            prompt_with_chat_template = target_tokenizer.apply_chat_template(chat, add_generation_prompt=False, tokenize=False)
            if self.rank == 0 and i == 0:
                # for debugging purpose
                print(f"Switch template. chat: {prompt_with_chat_template}")

            # the maximum length is actually determined by the reward model itself
            max_length = self.config.get("max_length", src_max_length)
            if max_length is None:
                max_length = src_max_length

            model_inputs = target_tokenizer(prompt_with_chat_template, return_tensors="pt", add_special_tokens=False)
            input_ids, attention_mask = verl_F.postprocess_data(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                max_length=max_length,
                pad_token_id=target_tokenizer.pad_token_id,
                left_pad=False,  # right padding
                truncation=self.config.get("truncation", "right"),
            )  # truncate from the right

            rm_input_ids.append(input_ids)
            rm_attention_mask.append(attention_mask)

        rm_input_ids = torch.cat(rm_input_ids, dim=0)
        rm_attention_mask = torch.cat(rm_attention_mask, dim=0)

        rm_position_ids = compute_position_id_with_mask(rm_attention_mask)

        rm_inputs = {"input_ids": rm_input_ids, "attention_mask": rm_attention_mask, "position_ids": rm_position_ids}

        return DataProto.from_dict(rm_inputs)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_rm_score(self, data: DataProto):
        """给整批"prompt+回答"计算 RM 奖励分。

        调用者：训练循环里 rm_wg.compute_rm_score(new_batch)（仅模型打分路线；AgentPO 默认
        走规则判分的 AgentPORewardManager，不调这里）。@register(DP_COMPUTE_PROTO)：按 batch 切分。
        流程：(可选)切换 chat template 重新编码 -> 组 micro batch（use_dynamic_bsz 时按 token
        总量动态装箱，长短样本搭配防 OOM；否则按固定条数切）-> 逐个前向取序列级分数 ->
        按还原索引恢复原始顺序 -> 摊成 token 级奖励张量(rm_scores)返回。
        注意：这只是 RM 原始分，最终 reward 还要由 reward manager 与规则分等合成。
        """
        import itertools

        from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches

        # Support all hardwares
        data = data.to(torch.cuda.current_device())
        if self._do_switch_chat_template:
            rm_data = self._switch_chat_template(data)
        else:
            rm_input_ids = data.batch["input_ids"]
            rm_attention_mask = data.batch["attention_mask"]
            rm_position_ids = data.batch["position_ids"]
            rm_inputs = {
                "input_ids": rm_input_ids,
                "attention_mask": rm_attention_mask,
                "position_ids": rm_position_ids,
            }
            rm_data = DataProto.from_dict(rm_inputs)

        # Support all hardwares
        rm_data.batch = rm_data.batch.to(torch.cuda.current_device())

        # perform forward computation
        with self.ulysses_sharding_manager:
            rm_data = self.ulysses_sharding_manager.preprocess_data(data=rm_data)
            data = self.ulysses_sharding_manager.preprocess_data(data=data)

            use_dynamic_bsz = self.config.use_dynamic_bsz
            if use_dynamic_bsz:
                max_token_len = self.config.forward_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                micro_batches, indices = rearrange_micro_batches(batch=rm_data.batch, max_token_len=max_token_len)
            else:
                micro_batches = rm_data.batch.split(self.config.micro_batch_size_per_gpu)
            output = []
            for micro_batch in micro_batches:
                rm_score = self._forward_micro_batch(micro_batch)
                output.append(rm_score)
            scores = torch.cat(output, dim=0)  # (batch_size)

            if use_dynamic_bsz:
                indices = list(itertools.chain.from_iterable(indices))
                assert len(indices) == scores.size(0), f"{len(indices)} vs. {scores.size()}"
                revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
                scores = scores[revert_indices]

            token_level_scores = self._expand_to_token_level(data, scores)
            # Note that this is only the scores, may not be the final rewards used to train RL
            output = DataProto.from_dict(tensors={"rm_scores": token_level_scores})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        self.reward_module._handle.reshard(True)

        output = output.to("cpu")
        return output


# ================================= Async related workers =================================
# ---------------------------------------------------------------------------------
# 【AsyncActorRolloutRefWorker】异步 rollout 变体：vLLM 引擎交给外部 AsyncvLLMServer 托管，
# 生成请求直接打到 server（适合 agent/工具调用式的多轮异步生成），不再走同步的
# generate_sequences 入口。AgentPO 默认的同步训练流程不会用到这个类。
# ---------------------------------------------------------------------------------
class AsyncActorRolloutRefWorker(ActorRolloutRefWorker):
    """异步版 ActorRolloutRefWorker：继承父类全部逻辑，只改造 rollout 的构建与调用方式。"""

    def _build_rollout(self, trust_remote_code=False):
        """改造父类的构建逻辑：额外记录本 worker 在 vLLM 里的 TP/DP 编号，供 server 端路由。

        vllm_dp_rank/vllm_tp_rank 由全局 RANK 换算：RANK // tp_size = 第几个推理实例(dp)，
        RANK % tp_size = 实例内第几张卡(tp)。注意 vLLM 引擎在这里并未真正初始化，
        初始化被推迟到 AsyncvLLMServer 接管时执行。
        """
        rollout, rollout_sharding_manager = super()._build_rollout(trust_remote_code)

        # NOTE: rollout is not actually initialized here, it's deferred
        # to be initialized by AsyncvLLMServer.

        self.vllm_tp_size = self.config.rollout.tensor_model_parallel_size
        self.vllm_dp_rank = int(os.environ["RANK"]) // self.vllm_tp_size
        self.vllm_tp_rank = int(os.environ["RANK"]) % self.vllm_tp_size

        # used for sleep/wake_up
        rollout.sharding_manager = rollout_sharding_manager

        return rollout, rollout_sharding_manager

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        """异步版不支持同步生成入口：调用直接抛错。生成请求应发给 AsyncvLLMServer，
        由 server 通过下面的 execute_method 驱动各 worker 上的 vLLM 分片干活。"""
        raise NotImplementedError("AsyncActorRolloutRefWorker does not support generate_sequences")

    # 【DIRECT_ROLLOUT_METHOD】特殊派发模式：driver 不切分数据，而是把"方法名+参数"原样透传，
    # 由 vLLM 的 ExternalRayDistributedExecutor 通过 collective_rpc 在每个 worker 上同步执行
    # （如 execute_model、sleep/wake_up 等引擎内部方法）。此方法已有 docstring，故只加行注释。
    @register(dispatch_mode=Dispatch.DIRECT_ROLLOUT_METHOD)
    def execute_method(self, method: Union[str, bytes], *args, **kwargs):
        """Called by ExternalRayDistributedExecutor collective_rpc."""
        if self.vllm_tp_rank == 0 and method != "execute_model":
            print(f"[DP={self.vllm_dp_rank},TP={self.vllm_tp_rank}] execute_method: {method if isinstance(method, str) else 'Callable'}")
        return self.rollout.execute_method(method, *args, **kwargs)
