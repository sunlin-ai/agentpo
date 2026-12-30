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
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

# ============================================================================
# main_dapo.py —— AgentPO 训练的【总入口】
# ============================================================================
# 运行方式（见 scripts/train.sh）：  python3 -m agentpo.main_dapo  各种配置项...
#
# 【这个文件做什么】
# 它本身不做任何训练计算，而是一个"装配车间"：
#   1. 用 Hydra 读取命令行/配置文件里的所有超参数（config 对象）；
#   2. 启动 Ray（分布式计算框架，负责把任务调度到多张 GPU 上）；
#   3. 在 Ray 集群里组装出训练所需的全部零件：
#      - tokenizer（分词器：把文字切成模型认识的数字 token）
#      - 各种 Worker（真正占着 GPU 干活的进程，定义在 fsdp_workers.py）
#      - AgentPORewardManager（AgentPO 特有的奖励管理器，
#        定义在 reward_manager_agentpo.py —— 这是本论文最核心的创新点）
#      - RayDAPOTrainer（训练主循环，定义在 dapo_ray_trainer.py）
#   4. 调用 trainer.init_workers() 和 trainer.fit() 正式开始训练。
#
# 【AgentPO 一句话回顾】
# 用强化学习训练一个"协作者"小模型，让它给固定的"执行者"大模型
# 提供提示（assistant 模式）或挑错评语（critic 模式），
# 奖励 = 执行者最终有没有把数学题做对。
#
# 【名词解释】
# - Hydra：Facebook 开源的配置管理库，让你在命令行里用 key=value
#   的方式覆盖配置项（train.sh 里那一大串参数就是这么传进来的）。
# - Ray：分布式计算框架。单机多卡/多机多卡时，由它把不同的模型
#   （训练用的 actor、生成用的 rollout、参考模型 ref）放到不同 GPU 上，
#   并通过 RPC（远程过程调用）协调它们。
# ============================================================================

import os

import hydra
import ray

from .dapo_ray_trainer import RayDAPOTrainer


def get_custom_reward_fn(config):
    """从 config 指定的 .py 文件里动态加载"自定义判分函数"。

    AgentPO 的训练脚本（scripts/train.sh）里配置了：
        custom_reward_function.path=$HOME/agentpo/reward_fn.py
    所以这里会把 reward_fn.py 当作普通文件读进来、执行它，
    然后从里面取出名为 compute_score 的函数返回。

    这个 compute_score 就是"判卷老师"：给它模型的解答文本和标准答案，
    它返回 1.0（对）或 0.0（错）。后面它会被塞进奖励管理器
    （AgentPORewardManager），在每一步训练时给执行者的答案判分。

    参数:
        config: Hydra 配置对象，读取其中的 custom_reward_function.path / .name
    返回:
        判分函数本身（一个可调用对象）；没配置 path 时返回 None。
    """
    import importlib.util

    # 读取配置里的 custom_reward_function 小节；没配置时用空字典兜底
    reward_fn_config = config.get("custom_reward_function") or {}
    # path = 判分函数所在的 .py 文件路径（本项目是 agentpo/reward_fn.py）
    file_path = reward_fn_config.get("path")
    if not file_path:
        # 没配置自定义判分函数 → 返回 None，
        # 后面奖励管理器会退回用 verl 内置的默认判分逻辑
        return None

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Reward function file '{file_path}' not found.")

    # ---- 下面是 Python 的"动态导入"标准套路 ----
    # 意思：不走正常的 import 语句，而是按【文件路径】把一个 .py 文件
    # 加载成模块对象。这样用户随便放一个自己的判分脚本进来就能用，
    # 不需要改本项目的任何代码。
    spec = importlib.util.spec_from_file_location("custom_module", file_path)
    module = importlib.util.module_from_spec(spec)
    try:
        # 真正执行该文件里的代码（定义函数、导入依赖等）
        spec.loader.exec_module(module)
    except Exception as e:
        raise RuntimeError(f"Error loading module from '{file_path}'") from e

    # name = 要取出的函数名（本项目配置的是 compute_score）
    function_name = reward_fn_config.get("name")

    if not hasattr(module, function_name):
        raise AttributeError(f"Reward function '{function_name}' not found in '{file_path}'.")

    print(f"using customized reward function '{function_name}' from '{file_path}'")

    return getattr(module, function_name)


# @hydra.main 把这个函数变成"配置驱动"的入口：
# - config_path="config"：去本文件旁边的 config/ 目录找 YAML 配置文件
#   （【注意】当前仓库里缺少 agentpo/config/dapo_trainer.yaml，
#    直接运行会报找不到配置的错误，需要自己补齐或从官方仓库获取）
# - config_name="dapo_trainer"：默认读 dapo_trainer.yaml
# - 命令行里的 key=value（train.sh 传的那一大串）会覆盖 YAML 里的同名项，
#   最终打包成 config 对象传给 main()
@hydra.main(config_path="config", config_name="dapo_trainer", version_base=None)
def main(config):
    """程序真正的入口：拿到最终配置后交给 run_ppo 去启动训练。"""
    run_ppo(config)


def run_ppo(config) -> None:
    """初始化 Ray 集群，然后把整个训练任务丢给远程的 TaskRunner 执行。

    为什么不在本进程直接训练，而要绕一层 TaskRunner？
    因为 Ray 集群的"头节点(head)"负责调度，不应该被重活占用；
    把训练流程本身也做成一个 Ray 远程任务（@ray.remote），
    让 Ray 把它安排到工作节点上跑，这是 verl 框架的标准做法。
    """
    if not ray.is_initialized():
        # this is for local ray cluster
        # 启动本机 Ray 集群；runtime_env 给所有远程进程统一设置环境变量：
        # - TOKENIZERS_PARALLELISM=true：允许分词器多线程（消除警告）
        # - NCCL_DEBUG=WARN / VLLM_LOGGING_LEVEL=WARN：把底层库日志调安静，
        #   否则多卡训练时屏幕会被日志淹没
        ray.init(
            runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_LOGGING_LEVEL": "WARN"}},
            num_cpus=config.ray_init.num_cpus,
        )

    # TaskRunner.remote() 在 Ray 集群里创建一个远程任务实例，
    # runner.run.remote(config) 远程执行训练装配流程，
    # ray.get(...) 阻塞等待它跑完（也就是等整个训练结束）。
    runner = TaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1)  # please make sure main_task is not scheduled on head
class TaskRunner:
    """训练任务的"总装配工"（运行在 Ray 工作节点上）。

    它的 run() 方法按顺序完成：
      ① 打印/解析配置 → ② 下载模型到本地 → ③ 建 tokenizer →
      ④ 决定用哪种 Worker（FSDP 或 Megatron）→ ⑤ 建角色-Worker 映射和 GPU 资源池 →
      ⑥ 选奖励管理器（AgentPO 用 "agentpo" 分支，这是本项目的关键改动）→
      ⑦ 组装 RayDAPOTrainer 并开训。
    """

    def run(self, config):
        """执行上面 ①~⑦ 的完整装配流程，最后进入训练主循环 fit()。"""
        # ① 打印并解析最终配置（方便在日志里核对这次实验用了哪些超参数）
        # print initial config
        from pprint import pprint

        from omegaconf import OmegaConf

        from verl.utils.fs import copy_to_local

        pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
        # OmegaConf.resolve：把配置里 ${xxx} 形式的引用替换成实际值
        OmegaConf.resolve(config)

        # 设置 TensorBoard（训练曲线可视化工具）的日志目录
        os.environ["TENSORBOARD_DIR"] = config.trainer.default_local_dir

        # ② 下载模型权重到本地磁盘
        # download the checkpoint from hdfs
        # copy_to_local：如果路径是 HDFS 等远程存储就先拷到本地；
        # 本地路径则原样返回。config.actor_rollout_ref.model.path 就是
        # train.sh 里的 MODEL_PATH（如 Qwen2.5-3B-Instruct 的权重目录）。
        local_path = copy_to_local(config.actor_rollout_ref.model.path)

        # ③ 建分词器 tokenizer 和多模态处理器 processor
        # instantiate tokenizer
        from verl.utils import hf_processor, hf_tokenizer

        # tokenizer：文字 ↔ token 数字序列 的双向转换器（"hf"=HuggingFace）
        tokenizer = hf_tokenizer(local_path)
        # processor：处理图片/视频输入的多模态封装；纯文本模型时基本用不到
        processor = hf_processor(local_path, use_fast=True)  # used for multimodal LLM, could be none

        # ④ 根据配置选择分布式训练后端，确定 Worker 类
        # define worker classes
        if config.actor_rollout_ref.actor.strategy == "fsdp":
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            # FSDP（Fully Sharded Data Parallel，全分片数据并行）：
            # PyTorch 官方的省显存方案——把模型参数切片分到每张 GPU 上，
            # 用哪片才临时拼哪片。本项目 train.sh 用的就是这条路。
            # 注意：这里的 ActorRolloutRefWorker/CriticWorker 来自【本项目】的
            # fsdp_workers.py（相对导入 from .fsdp_workers），是 verl 同名文件的
            # 改造版，加入了 AgentPO 需要的 focal/balance 加权等逻辑。
            from verl.single_controller.ray import RayWorkerGroup
            from .fsdp_workers import ActorRolloutRefWorker, CriticWorker

            ray_worker_group_cls = RayWorkerGroup

        elif config.actor_rollout_ref.actor.strategy == "megatron":
            # Megatron：NVIDIA 的另一种大模型并行方案（本项目不用，了解即可）
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
            from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker

            ray_worker_group_cls = NVMegatronRayWorkerGroup

        else:
            raise NotImplementedError

        # ⑤ 定义"角色 → Worker 类"的映射和 GPU 资源池
        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

        # verl 把训练参与方抽象成几个"角色(Role)"：
        # - Role.ActorRollout：被训练的策略模型（AgentPO 里就是"协作者"），
        #   既负责训练更新（actor），也负责生成回答（rollout，用 vLLM 加速）
        # - Role.Critic：价值网络（GRPO 算法不需要它，但框架仍会创建；
        #   adv_estimator=grpo 时训练中不会真正用到）
        # - Role.RefPolicy：参考模型（冻结的初始权重副本，用于算 KL 散度，
        #   防止模型训飞；KL 关闭时实际不参与计算）
        # ray.remote(类) 把普通类变成可远程实例化的 Ray Actor 类
        role_worker_mapping = {
            Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
            Role.Critic: ray.remote(CriticWorker),
            Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
        }

        # 资源池：本项目把所有角色塞进同一个"global_pool"，
        # 即所有模型分时复用同一批 GPU（verl 的"混合引擎"设计——
        # 生成时 GPU 跑 vLLM，训练时同一批 GPU 跑 FSDP，来回切换，省卡）。
        # [每节点GPU数] * 节点数
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
            Role.RefPolicy: global_pool_id,
        }

        # we should adopt a multi-source reward function here
        # - for rule-based rm, we directly call a reward score
        # - for model-based rm, we call a model
        # - for code related prompt, we send to a sandbox if there are test cases
        # - finally, we combine all the rewards together
        # - The reward type depends on the tag of the data
        # （可选）神经网络奖励模型 RewardModelWorker：
        # 用一个专门训练的"打分模型"给回答打分。AgentPO 不用它——
        # AgentPO 的奖励来自"执行者是否做对题"的规则判分（reward_fn.py），
        # train.sh 里 reward_model.enable 为 False 时这整段都会跳过。
        if config.reward_model.enable:
            if config.reward_model.strategy == "fsdp":
                from .fsdp_workers import RewardModelWorker
            elif config.reward_model.strategy == "megatron":
                from verl.workers.megatron_workers import RewardModelWorker
            else:
                raise NotImplementedError
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel] = global_pool_id

        # reference model
        # （可选）只有当奖励里要加 KL 惩罚、或损失函数里要用 KL 项时，
        # 才需要参考模型（RefPolicy）。KL 散度：衡量"训练中的模型"与
        # "初始模型"输出分布差多远的指标，用来防止模型为了刷分胡说八道。
        # AgentPO 的 train.sh 把两个 KL 开关都设成 False（kl_coef=0），
        # 所以这段一般不生效。
        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        # ⑥ 选择奖励管理器（Reward Manager）——AgentPO 的关键分支！
        # 奖励管理器负责：把一批"题目+模型回答"变成一条条数值奖励。
        # train.sh 里配置 reward_model.reward_manager=agentpo，
        # 所以实际走的是最后一个 elif，使用本项目自己写的
        # AgentPORewardManager（reward_manager_agentpo.py）：
        # 它会调用外部"执行者"大模型解题，用执行者的对错当奖励。
        # 前三个分支（naive/prime/dapo）是 verl 框架自带的通用实现，保留作对照。
        reward_manager_name = config.reward_model.get("reward_manager", "naive")
        if reward_manager_name == "naive":
            from verl.workers.reward_manager import NaiveRewardManager
            reward_manager_cls = NaiveRewardManager
        elif reward_manager_name == "prime":
            from verl.workers.reward_manager import PrimeRewardManager
            reward_manager_cls = PrimeRewardManager
        elif reward_manager_name == "dapo":
            from verl.workers.reward_manager import DAPORewardManager
            reward_manager_cls = DAPORewardManager
        elif reward_manager_name == "agentpo":
            from .reward_manager_agentpo import AgentPORewardManager
            reward_manager_cls = AgentPORewardManager
        else:
            raise NotImplementedError

        # ⑦ 实例化训练用的奖励管理器
        # compute_score = 上面动态加载的判分函数（reward_fn.py 的 compute_score）
        compute_score = get_custom_reward_fn(config)
        # 注意这几个 AgentPO 特有的参数（verl 原版管理器没有）：
        # - actor_model：执行者模型的名字（如 Llama-3.2-3B），
        #   奖励管理器拿它去 llm_fn.py 查 API 地址
        # - cooperation_mode：合作模式，"assistant"（给提示）或 "critic"（挑错），
        #   决定给执行者拼什么样的 prompt
        # - num_examine=0：训练时不往控制台打印样本（省刷屏）
        reward_fn = reward_manager_cls(
            tokenizer=tokenizer,
            num_examine=0,
            compute_score=compute_score,
            reward_fn_key=config.data.reward_fn_key,
            max_resp_len=config.data.max_response_length,
            overlong_buffer_cfg=config.reward_model.overlong_buffer,
            actor_model=config.reward_model.actor_model,
            cooperation_mode=config.algorithm.cooperation_mode
        )

        # Note that we always use function-based RM for validation
        # 验证（做测试集评估）用的奖励管理器，和上面几乎一样，
        # 区别是 num_examine=1：每个数据源打印 1 条样本，方便人工抽查。
        val_reward_fn = reward_manager_cls(
            tokenizer=tokenizer,
            num_examine=1,
            compute_score=compute_score,
            reward_fn_key=config.data.reward_fn_key,
            max_resp_len=config.data.max_response_length,
            overlong_buffer_cfg=config.reward_model.overlong_buffer,
            actor_model=config.reward_model.actor_model,
            cooperation_mode=config.algorithm.cooperation_mode
        )
        # 资源池管理器：把 ⑤ 定义的角色-Worker 映射和 GPU 池子绑在一起
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        # ⑧ 组装训练器并开始训练！
        # RayDAPOTrainer（dapo_ray_trainer.py）继承自 verl 的 RayPPOTrainer，
        # 实现了 DAPO 风格的训练主循环（生成→奖励→优势→更新→验证→存档）。
        trainer = RayDAPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
        )
        # init_workers()：真正在各张 GPU 上把模型、vLLM 引擎等创建出来
        trainer.init_workers()
        # fit()：进入训练循环，直到跑完 total_epochs（train.sh 里是 1 轮）
        trainer.fit()


# 只有以 `python -m agentpo.main_dapo` 方式直接运行本文件时才执行 main()；
# 被别的模块 import 时不执行（Python 标准入口写法）。
if __name__ == "__main__":
    main()
