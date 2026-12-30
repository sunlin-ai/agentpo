# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
Single Process Actor
"""
# =====================================================================================================
# 【文件总览 —— 写给完全没接触过强化学习的读者】
#
# 本文件实现 DataParallelPPOActor：单张 GPU（进程）上"策略模型"的前向计算与参数更新。
# 它是 dapo_ray_trainer.py 里 update_actor / compute_log_prob 被 Ray 分发到每张卡后，
# 真正落地干活的那段代码。你可以把它理解成 PPO/GRPO 算法的"计算内核"。
#
# 一、先厘清名词（本项目里的坑）：
#   - 论文语境的"执行者 Actor" = 固定的外部大模型（走 API，不训练）。
#   - 本文件的 "actor" = verl 框架里【被训练的策略模型】= AgentPO 的"协作者(Collaborator)"。
#     二者只是重名，含义完全不同！本文件从头到尾处理的都是"协作者"的训练。
#
# 二、这个类要做三件事：
#   1) compute_log_prob：只做前向、不更新参数。算出"当前策略对自己生成的每个 token 的
#      对数概率(log_prob)"，供训练器当 old_log_probs 基准用；也能顺带算"熵(entropy)"。
#   2) update_policy：核心！算 PPO 损失 → 反向传播 → 更新参数。AgentPO 在这里插入了
#      三种"优势重加权"开关（focal / balance / thres），是本文件相对原版最大的改动。
#   3) _forward_micro_batch：上面两者共用的"跑一小批数据过模型"的底层实现。
#
# 三、几个贯穿全文的性能优化概念（都用大白话解释）：
#   - micro-batch（微批）：一次要训练的数据太多、显存装不下，就切成一小块一小块，
#     逐块前向+反向、把梯度累加起来（梯度累积），效果等同一次性算完。
#   - remove-padding（去 pad / rmpad）：一个批里句子长短不一，短的要补很多无意义的填充
#     token(pad)。去 pad 就是先把所有真实 token"压紧"成一长条再喂给模型，算完再还原，
#     省下大量对填充位的无效计算（依赖 flash_attn 的变长注意力）。
#   - Ulysses 序列并行(sp)：当单条序列特别长、一张卡放不下时，把"序列"切成几段分给多张卡
#     并行算注意力，最后再拼回来。sp_size>1 表示启用。
#   - FSDP：PyTorch 的"完全分片数据并行"，把模型参数/梯度/优化器状态切片分散到多卡省显存；
#     更新时要做跨卡的梯度裁剪（见 _optimizer_step）。
#   - torch.compile / 融合核(fused kernels)：把多个小算子编译/融合成一个大算子，减少显存
#     读写和内核启动开销，跑得更快。
# =====================================================================================================

import math
import itertools
import logging
import os
from typing import Tuple
from collections import defaultdict

import torch
from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor

# ------------------------------ 依赖导入区（每个 import 是干什么的） ------------------------------
# math/itertools/logging/os：Python 标准库（数学、迭代工具、日志、读环境变量）。
# defaultdict：带默认值的字典（按键分组收集数据时很方便）。
# torch：PyTorch 深度学习框架；nn：神经网络模块基类。
# flash_attn.bert_padding：FlashAttention 库提供的"去 pad 四件套"——
#   unpad_input(把一批带填充的序列压紧)、pad_input(算完还原回矩阵)、
#   index_first_axis(按行号取行)、rearrange(张量变形)；remove-padding 优化全靠它们。
# FSDP：PyTorch 的完全分片数据并行包装器（v1）；FSDPModule/fsdp2_clip_grad_norm_ 是 v2 对应物。
# verl_F：verl 的张量工具集（如 masked_mean 只对真实 token 求平均、entropy_from_logits 算熵）。
# DataProto：verl 的标准数据容器（张量+numpy+配置元信息打成一包）。
# core_algos：PPO 核心算法三件套——
#   compute_policy_loss(PPO 裁剪损失)、kl_penalty(新旧/参考策略的 KL 散度惩罚)、
#   agg_loss(把逐 token 的损失矩阵按指定方式聚合成一个标量)。
# GPUMemoryLogger：装饰器，在函数前后打印 GPU 显存占用，方便排查爆显存。
# get_reverse_idx/rearrange_micro_batches：动态批大小工具——按"每批 token 总数上限"
#   重排/切分微批（长短句搭配着装，比固定条数更省显存），并记录如何还原原顺序。
# logprobs_from_logits：从模型输出的 logits（每个词的原始打分）中取出"目标 token 的对数概率"。
# ulysses 两函数：Ulysses 序列并行的"切分输入"与"收集输出并去 pad"。
# BasePPOActor：verl 的策略模型基类，本文件的类继承它。
# --------------------------------------------------------------------------------------------------

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


# =====================================================================================================
# 下面是三个"优势重加权"辅助函数（AgentPO 论文的特有设计）。
#
# 先复习：优势(advantage)是 RL 的更新信号——正优势=这条回答比同题平均好，要提高它的
# 生成概率；负优势=比平均差，要压低。GRPO 里同一条回答的每个 token 共享同一个优势值
# （所以 advantages 形状是 (批大小, 回答长度)，但每行内的值都一样）。
#
# 这三个函数的共同思路：不是所有样本都值得"全力"学习——
#   - focal 加权(get_resp_weight)：借鉴目标检测里的 focal loss 思想，对"模型已经很有把握"
#     的样本降低学习力度，把力气留给还没学会的样本；
#   - 不平衡加权(get_unbalance_weight/cal_unbalance_alpha)：一道题的 n 个回答如果
#     "对:错"悬殊（如 3:1），占多数的那一侧样本要降权，防止模型被多数派带偏。
# =====================================================================================================
def get_resp_weight(advantages, sentence_logps, step_ratio, gamma=1.0):
    """
    【做什么】focal 加权：按"整句把握程度"给每条回答算一个 0~0.5 的附加权重 alpha。
    调用处会做 advantages = (1 + alpha) * advantages，即把握不足的样本最多被放大 1.5 倍，
    把握十足的样本几乎不放大——让模型优先从"还没学会"的样本中学习。

    【输入】
      advantages：优势张量，形状 (bsz, response_len)，每行共享同一优势值；
      sentence_logps：每条回答的"整句对数概率" = 该行所有 token 的 log_prob 之和。
          它 ≤ 0；越接近 0 说明模型对整句话越有把握（概率=exp(logp) 越接近 1）；
      step_ratio：训练进度（0→1），由训练器经 meta_info 传来。这里用作权重的【下限】：
          训练越到后期，下限越高 → alpha 被压得越小 → focal 放大作用逐渐退场；
      gamma：聚焦强度指数（类似 focal loss 的 γ），越大则对"高把握样本"的压制越狠。

    【输出】alpha：形状 (bsz,) 的权重张量，取值范围 [0, 0.5]。
    【为什么这样设计】直觉版："模型自己都很有把握的回答，答对了不值得大惊小怪（少学点），
    答错了更是异常信号（也少放大，避免被偶发错误带偏）；没把握的回答才是学习重点。"
    """
    # 第 1 步：找出"负优势"的行（这条回答比同题平均差，要被压制的）。
    # advantages.mean(dim=1)：每行取平均——因为一行内优势值相同，平均即取出该值；<0 得布尔掩码。
    mask_adv=advantages.mean(dim=1)<0
    # 第 2 步：整句对数概率 → 整句概率 p = exp(logp)（0~1 之间），clamp 是"夹取"防数值越界。
    # .detach()：从计算图里摘出来——alpha 只当"权重系数"用，不希望梯度流回这条路径。
    sentence_logps_detach=torch.clamp(torch.exp(sentence_logps.detach()),0,1)
    # 第 3 步【关键翻转】：对负优势的行，把 p 换成 1-p。
    # 效果统一成一个视角："模型对当前这条回答所代表行为的确信度"——
    #   正优势行（好回答）：模型越有把握生成它（p 大）→ 越不需要再使劲学；
    #   负优势行（差回答）：模型越没把握生成它（p 小 → 1-p 大）→ 说明这错误是偶发的，
    #     压制力度不必太大；反之模型很有把握地犯错（p 大 → 1-p 小）才值得重点压制。
    sentence_logps_detach[mask_adv] = 1 - sentence_logps_detach[mask_adv]
    # 第 4 步：把"确信度"夹到 [step_ratio, 1]——训练进度越靠后下限越高，
    # 确信度整体被抬高 → 下一步的 alpha 变小 → focal 加权随训练推进逐渐淡出。
    sentence_logps_detach=torch.clamp(sentence_logps_detach,step_ratio,1)
    # 第 5 步：alpha = (1 - 确信度)^gamma。确信度越高 → alpha 越小（放大越少）；
    # gamma 越大，衰减曲线越陡（对高确信样本压得越狠）。
    alpha=1-sentence_logps_detach
    alpha=alpha.pow(gamma)
    # 第 6 步：最终把 alpha 夹在 [0, 0.5]——放大倍数 (1+alpha) 最多 1.5 倍，防止训练不稳。
    alpha=torch.clamp(alpha,0, 0.5)
    return alpha


def get_unbalance_weight(uids, advantages,step_ratio,roll_out_num,alpha_max=0.5):
    """
    【做什么】组内"对/错不平衡"降权：给每条回答算一个降权系数 unbalance_weight。
    背景：GRPO 里同一道题(uid 相同)的 n=roll_out_num 个回答为一组。如果组内"对的"和
    "错的"数量悬殊（比如 3 对 1 错），优势归一化后，少数派一侧的梯度信号会被多数派淹没/扭曲，
    模型容易学成"随大流"。本函数给【占多数的那一侧】样本打上降权系数（0~alpha_max），
    少数派保持默认 0（即不降权）。

    【输入】
      uids：每条回答所属题目的唯一编号（numpy 数组，同题的 n 条共享一个 uid）；
      advantages：优势张量 (bsz, response_len)，每行共享同一优势值（行均值即该条的优势）；
      step_ratio：训练进度(0→1)，用来限制降权上限为 1-step_ratio（越到后期越少降权）；
      roll_out_num：每题采样的回答数 n（组大小；调用处目前写死为 4）；
      alpha_max：降权系数的最大值（默认 0.5）。

    【输出】unbalance_weight：形状 (bsz,) 的张量；多数派样本=按不平衡程度查表得到的降权值，
      其余样本=0。
    【注意】本文件 update_policy 里虽然计算了它，但（在当前代码中）并没有真正乘进优势/损失，
      详见文件末尾"疑似问题"说明——此处仅如实注释代码行为。
    """
    # 每条回答的"句级优势"：一行内优势值相同，按行取均值即得，形状 (bsz,)。
    advantages_sentence=advantages.mean(dim=1)
    # 初始化输出：全 0（zeros_like=造一个形状/dtype/设备相同的零张量）→ 默认不降权。
    unbalance_weight=torch.zeros_like(advantages_sentence)
    # 搬到 CPU 转成 numpy，方便下面用 Python 循环按 uid 分组。
    advantages_sentence= advantages_sentence.cpu().numpy()

    # 按题目分组：uid → 该题所有回答的 [优势值] 和 [行号]。
    # enumerate+zip：同时拿到行号 id、题目编号 uid、优势值 adv。
    uid2advantage_vals = defaultdict(list)
    uid2ids_vals = defaultdict(list)
    for id,(uid, adv) in enumerate(zip(uids, advantages_sentence)):
        uid2advantage_vals[uid].append(adv)
        uid2ids_vals[uid].append(id)

    # 遍历每个题目组，分别判断该组的"对/错"是否悬殊，并给多数派打降权系数。
    for uid, advantage_vals in uid2advantage_vals.items():
        # ids：该组各回答在整个批中的行号（后面按行号把权重写回去）。
        ids=uid2ids_vals[uid]
        # 数组内"对/错"条数：优势>0 视作"答对了"（0/1 奖励下，对的回答优势必为正），
        # 其余为"答错"。num_wrong = 组大小 - num_correct（见下一行）。
        num_correct = sum(1 for x in advantage_vals if x > 0)
        num_wrong=len(advantage_vals)-num_correct 
        
        # diff = |对数 - 错数|：不平衡程度（0=完全均衡如 2:2；越大越悬殊如 4:0）。
        diff=abs(num_correct-num_wrong)
        # 按不平衡程度查表得到降权系数 alpha（详见下方 cal_unbalance_alpha 的注释）。
        alpha=cal_unbalance_alpha(roll_out_num, diff, alpha_max)

        # 挑出"占多数的一侧"的行号：
        # 错得多（num_wrong>num_correct，如 1对3错）→ 降权对象是"错"的那几条（优势<0 的行）；
        # 对得多（如 3对1错）→ 降权对象是"对"的那几条（优势>0 的行）。
        if num_wrong>num_correct:
            ids_mask= [id for value, id in zip(advantage_vals, ids) if value < 0]
        else:
            ids_mask=[id for value, id in zip(advantage_vals, ids) if value > 0]
            
        # 把降权系数写回多数派的行；上限 1-step_ratio：训练前期(step_ratio小)允许降得多，
        # 后期(step_ratio→1)上限趋近 0 → 基本不再降权（与 focal 加权的"随进度淡出"呼应）。
        unbalance_weight[ids_mask]=torch.clamp(torch.tensor(alpha),0.0,1-step_ratio)
    return unbalance_weight
       
    
def cal_unbalance_alpha(roll_out_num, diff, alpha_max=0.5):
    """
    【做什么】根据"组内对错数量差 diff"查表算出降权系数 alpha：diff 越大（越不平衡）
    → alpha 越大（对多数派降权越狠），但最大不超过 alpha_max；完全均衡或查不到 → 0。

    【输入】roll_out_num：组大小 n（每题回答数）；diff：|对数-错数|；alpha_max：系数上限。
    【输出】alpha（float，0 ≤ alpha ≤ alpha_max）。

    【查表的构造逻辑（用 n=4 走一遍）】
      sequence = [2]：n=4 时 diff 只可能是 4/2/0，代码把"全对全错(diff=4)"和
        "完全均衡(diff=0)"都排除在降权之外（全对/全错组优势为 0 且通常已被动态采样筛掉；
        2:2 本来就均衡无需降权），只剩 diff=2（即 3:1）这一档。
      alpha_list = [0.5]：把 [0, alpha_max] 区间均匀切成 N=len(sequence)+1 档，
        再砍掉最后一档（对应 diff=0 的 0 值），得到与 sequence 一一对应的系数表。
      所以 n=4 时：diff=2 → alpha=0.5，其余 → 0。
      n=8 时类似：sequence=[6,4,2]，alpha_list=[0.5, 0.333, 0.167]（差得越多降得越狠）。
    """
    # 候选 diff 档位：从 n 往下每隔 2 取一个（对错的差只能是 n, n-2, ..., 0），
    # [1:] 先砍掉最大的 diff=n（全对/全错，不降权）。
    sequence = list(range(roll_out_num, -1, -2))[1:]
    # n 为偶数时序列末尾是 0（完全均衡），也砍掉——均衡组不需要降权。
    if roll_out_num % 2 == 0:
        sequence = sequence[:-1]
    # N = 档位数 + 1：多出的 1 档用来当等差数列的"终点 0"。
    N = len(sequence) + 1

    # 构造等差系数表：从 alpha_max 开始，每项递减 d=-alpha_max/(N-1)，共 N 项，最后一项是 0。
    alpha_list = []
    for id in range(N):
        d = -alpha_max / (N - 1)
        x_id = alpha_max + id * d
        alpha_list.append(x_id)
    # 砍掉最后的 0 → 系数表与 sequence 一一对应（diff 越大对应越靠前的、越大的系数）。
    alpha_list = alpha_list[:-1]

    # 查表：当前 diff 在档位表里 → 取对应系数；不在（如全对全错/完全均衡）→ 0（不降权）。
    alpha = 0
    if diff in sequence:
        alpha = alpha_list[sequence.index(diff)]

    return alpha


# =====================================================================================================
# 主类：DataParallelPPOActor —— "数据并行 PPO 策略模型"
#
# 每张 GPU 上各有一个本类的实例（这就是"数据并行"：模型复制多份、数据切分多份）。
# Ray worker 收到训练器发来的 DataProto 后，转手交给它：
#   - compute_log_prob(...)：只前向，算每个回答 token 的对数概率（和可选的熵）；
#   - update_policy(...)：算 PPO 损失、反向传播、更新参数（AgentPO 的三种加权开关在这里生效）。
# =====================================================================================================
class DataParallelPPOActor(BasePPOActor):
    """
    单卡上的 PPO/GRPO 策略模型执行器（被训练的"协作者"模型的计算内核）。

    继承自 verl 的 BasePPOActor 基类。持有的关键成员：
      - actor_module：真正的神经网络（Transformer 语言模型），可能已被 FSDP 包装成分片模式；
      - actor_optimizer：优化器（负责按梯度更新参数；为 None 时本实例只当"参考模型"用，
        参考模型=冻结的初始模型副本，只算概率不训练）；
      - config：本模块的全部开关配置（是否去 pad、是否序列并行、各损失系数、
        AgentPO 的 use_focal_weight / use_balance_weight / use_thres_weight 等）。
    """
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        # 基类保存 config；再把模型和优化器挂到 self 上。
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        # use_remove_padding：是否启用"去 pad 加速"（见文件头概念解释）。
        # self.config.get(键, 默认值)：配置里没写这项时用默认值。
        self.use_remove_padding = self.config.get("use_remove_padding", False)
        print(f"Actor use_remove_padding={self.use_remove_padding}")
        # use_fused_kernels：是否启用"融合核"——把 lm_head 线性层 + log_prob/熵计算
        # 融合成一个算子，避免物化巨大的 logits 矩阵（词表几万维 × 序列长，非常吃显存）。
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        # Ulysses 序列并行大小：>1 表示把长序列切给多张卡并行算（见文件头概念解释）。
        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        # "从 logits 算熵"的函数：熵 = -Σ p·log(p)，衡量模型输出分布的不确定度。
        # torch.compile：把该函数编译成优化过的 GPU 内核（默认开启），跑得更快；
        # dynamic=True 表示允许输入形状变化（批大小/序列长每步不同），避免反复重编译。
        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else verl_F.entropy_from_logits
        )

        # 启用融合核时，实例化 FusedLinearForPPO（lm_head + log_prob/熵 的融合实现）。
        if self.use_fused_kernels:
            from verl.utils.experimental.torch_functional import FusedLinearForPPO

            self.fused_linear_for_ppo = FusedLinearForPPO()

            # FusedLinearForPPO has an error when compiled, disable for now
            # if self.config.get("use_torch_compile", True):
            #     self.fused_linear_for_ppo.compile(dynamic=True)

    # ===============================================================================================
    # 底层前向：把"一小批(micro-batch)数据"喂进模型，算出回答部分每个 token 的
    # 对数概率 log_prob（和可选的熵 entropy）。compute_log_prob 与 update_policy 都调用它。
    #
    # 【最重要的背景知识：语言模型怎么算 log_prob？】
    # 语言模型是"预测下一个词"的：位置 i 的输出 logits（对词表中每个词的打分向量）
    # 预测的是位置 i+1 的 token。因此"模型生成第 j 个回答 token 时的对数概率"要用
    # 【前一个位置 i-1】的 logits 来算。这就是下文两个"错位"操作的由来：
    #   - torch.roll(..., shifts=-1)：把标签序列整体左移一位，让位置 i 对上"下一个 token"；
    #   - 切片 [:, -response_length-1 : -1]：取"回答第一个 token 的前一位"到
    #     "回答最后一个 token 的前一位"这段位置的输出，恰好一一对应回答的每个 token。
    # log_prob = 目标 token 在 softmax 概率分布下的对数值：越接近 0 模型越"确信"这个 token。
    #
    # 【输入】micro_batch：一小批数据（dict/TensorDict，含 input_ids/attention_mask/
    #   position_ids/responses 等）；temperature：温度系数（生成时的随机度缩放，
    #   算概率前要把 logits 除以它，保证与生成时的分布一致）；calculate_entropy：是否顺带算熵。
    # 【输出】(entropy, log_probs)：形状均为 (bs, response_len)；不算熵时 entropy=None。
    # ===============================================================================================
    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        # 回答部分的最大长度（含填充），后面切片取"回答段"要用。
        response_length = micro_batch["responses"].size(-1)
        # 多模态输入（图片特征等）：AgentPO 纯文本任务下这里是空字典，直接跳过。
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        # autocast：混合精度——前向计算自动用 bfloat16（一种 16 位浮点，省一半显存、
        # 算得快，数值范围与 32 位相同不易溢出），关键处仍保持高精度。
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            # 取出模型输入三件套：token 编号 / 有效位掩码 / 位置编号。
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            # Qwen2-VL 等视觉模型的位置编号是 3 维的（mrope：时间/高/宽三套位置），
            # 需要转置成模型要求的维度顺序；纯文本模型不会进这个分支。
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            # ======================= 分支一：启用 remove-padding（去 pad 加速） =======================
            # 思路：把整个批的真实 token"抽出来压紧"成一条长序列 (total_nnz)，
            # 一次性喂给支持"变长注意力"的 FlashAttention，完全跳过填充位的计算。
            if self.use_remove_padding:
                # unpad_input：按 attention_mask 把所有真实 token 压紧成 (total_nnz, 1) 的长条；
                # indices：记住"每个真实 token 原来在矩阵里的行号"，算完后靠它还原（pad_input）。
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                # 位置编号也要同样压紧（rotary=旋转位置编码，模型需要知道每个 token 的原始位置，
                # 压紧后若不带上正确的 position_ids，模型会以为它们都挤在开头，注意力就错了）。
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # for compute the log_prob
                # 【错位标签】把压紧的 token 序列整体左移一位（roll 是循环移位）：
                # 位置 i 存的变成"原位置 i+1 的 token"，正好当"位置 i 的预测目标（标签）"。
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                # 序列并行开启时：先补齐到 sp_size 的整数倍，再切成 sp_size 段，本卡只算自己那段
                # （每张卡处理长序列的 1/sp，算完再互相交换/拼接）。
                if self.use_ulysses_sp:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                # 模型前向：attention_mask 传 None + 带压紧的 position_ids，
                # HuggingFace 模型据此走 flash_attn_varlen（变长注意力）路径，自动按原句子边界
                # 隔离注意力（不同句子的 token 互相看不见）。use_cache=False：这是训练/打分
                # 不是逐字生成，不需要 KV 缓存。
                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                )  # prevent model thinks we are generating

                # 路径 A：融合核——不把完整的 logits 大矩阵算出来，而是把
                # "hidden_states × 词表权重 + 取对数概率 + 算熵"融合在一起算，大幅省显存。
                # （hidden_states=模型每个位置的内部向量；lm_head.weight=词表投影矩阵，
                #   两者相乘才得到每个词的 logits。）
                if self.use_fused_kernels:
                    hidden_states = output.last_hidden_state
                    vocab_weights = self.actor_module.lm_head.weight

                    log_probs, entropy_rmpad = self.fused_linear_for_ppo(
                        hidden_states=hidden_states.squeeze(0),
                        vocab_weights=vocab_weights,
                        input_ids=input_ids_rmpad_rolled,
                        temperature=temperature,
                    )

                else:
                    # 路径 B（常规）：先算出完整 logits（每个位置对词表所有词的打分），再逐个处理。
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)

                    # logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    # 除以温度：还原成"生成时"用的概率分布（生成时 logits 就除过 temperature，
                    # 打分口径必须一致，否则 old_log_prob 会系统性偏差）。div_ 带下划线=原地修改。
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    # logprobs_from_logits：对每个位置，取"标签 token"（即错位后的下一个 token）
                    # 的 log-softmax 值 → 就是模型生成该 token 的对数概率。
                    # inplace_backward=True 时反向传播直接在 logits 内存上原地算梯度（省显存）；
                    # 但若还要用 logits 算熵，就不能原地破坏它，故置 False。
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    # 熵 = -Σ p·log(p)：整个词表分布的不确定度（每个位置一个数）。
                    if calculate_entropy:
                        entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)

                # gather log_prob if sp > 1
                # 序列并行开启时：把各卡算出的"自己那一段"结果收集拼回完整长条，
                # 并去掉为切分而补的 pad。
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                # 还原：按之前记下的 indices，把压紧长条里的值放回原来的 (bsz, seqlen) 矩形位置
                # （填充位补 0）。至此每条样本又变回"题目+回答"的整齐矩阵。
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                # 【错位切片】只取"回答部分"的 log_prob/熵：
                # 位置 i 的输出对应"预测第 i+1 个 token"，所以要取
                # [-response_length-1 : -1]（回答首 token 的前一位 ~ 回答末 token 的前一位），
                # 恰好与 responses 的每个 token 一一对齐。题目部分的概率没人关心，丢掉。
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            # ============ 分支二：不去 pad、无序列并行（朴素直算，逻辑与分支一相同但更直白） ============
            else:  # not using rmpad and no ulysses sp
                # 整批直接前向（带上 attention_mask，让模型忽略填充位）。
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                )  # prevent model thinks we are generating

                # 融合核路径：先用错位切片取出"回答前一位"的 hidden_states，
                # 标签直接用 responses（回答的 token 本身），融合算出 log_prob 与熵。
                if self.use_fused_kernels:
                    hidden_states = output.last_hidden_state
                    vocab_weights = self.actor_module.lm_head.weight

                    log_probs, entropy = self.fused_linear_for_ppo(
                        hidden_states=hidden_states[:, -response_length - 1 : -1, :],
                        vocab_weights=vocab_weights,
                        input_ids=micro_batch["responses"],
                        temperature=temperature,
                    )

                else:
                    # 常规路径：logits 除以温度 → 错位切片只留"回答段" →
                    # 以 responses 为标签取对数概率 → （可选）算熵。
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)

            # 返回 (熵, 对数概率)，形状均为 (bsz, response_length)。
            return entropy, log_probs

    def _optimizer_step(self):
        """
        【做什么】执行一次"参数更新"：先做梯度裁剪，再让优化器按梯度更新模型参数。

        背景概念：
        - 梯度：损失函数对每个参数的"该往哪调、调多少"的指示；反向传播(backward)算出梯度，
          优化器(optimizer)按梯度实际修改参数。
        - 梯度裁剪(clip)：如果这一步梯度的总长度（范数 grad_norm）超过阈值，就整体等比缩小，
          防止个别异常样本造成"一步跨太大"把模型训崩——这与 PPO"小步更新"的思想一脉相承。

        【输入】无显式参数；使用 self.actor_module（模型）、self.actor_optimizer（优化器）、
        config.grad_clip（裁剪阈值）。
        【输出】grad_norm（裁剪前的梯度范数，作为监控指标返回；若梯度出现 NaN/Inf，
        则跳过本次更新并清零梯度，返回非有限值供上层记录）。
        """
        assert self.config.grad_clip is not None

        # 按模型的包装方式选对应的裁剪实现：
        # FSDP(v1)/FSDPModule(v2)：参数分散在多张卡上，裁剪前要先跨卡汇总各分片的梯度范数
        #（各卡必须得到同一个缩放系数，参数才保持一致）；普通单卡模型直接用 PyTorch 原生裁剪。
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        # 梯度出现 NaN/Inf（数值溢出，训练"炸了"的信号）→ 本步放弃更新并清空梯度，
        # 保住模型不被污染；rank 是本进程在分布式里的编号，打进警告日志方便定位是哪张卡。
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            # 一切正常：优化器按（已裁剪的）梯度更新模型参数——这一步才是真正"学到东西"。
            self.actor_optimizer.step()
        return grad_norm

    # ===============================================================================================
    # compute_log_prob：只前向、不训练——算"当前策略对已生成回答中每个 token 的对数概率"。
    # 训练器在两处用到它：
    #   ① fit 的 old_log_prob 阶段：PPO 更新公式需要"更新前策略"的概率作基准；
    #   ② _validate：AgentPO 用它顺带算验证集的整句概率和熵（calculate_entropy=True）。
    # 装饰器 @GPUMemoryLogger：进入/退出函数时打印显存占用，方便排查显存问题。
    # ===============================================================================================
    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        # eval()：把模型切到"评估模式"（关闭 dropout 等只在训练时用的随机层）。
        self.actor_module.eval()

        # 从 meta_info（随数据发来的配置便签）里取三样东西：
        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        # 只挑前向需要的字段（回答、输入、掩码、位置），其余不带以省内存。
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # 三种切微批(micro-batch)的方式：
        if has_multi_modal_inputs:
            # 多模态：按固定条数切（要连 non_tensor 的图片数据一起切，故用 chunk）。
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            # 动态批：不按"条数"而按"token 总数上限"切微批——把长短句搭配着装，
            # 每个微批 token 数尽量接近上限，显存利用率更高。indices 记录重排顺序，算完要还原。
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            # 普通：按固定条数 micro_batch_size 切。
            micro_batches = batch.split(micro_batch_size)

        # 逐微批前向，把结果收集进列表。
        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            # no_grad：本函数只求数值、不更新参数，关闭梯度记录可大幅省显存、加速。
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        # 把各微批的结果沿第 0 维拼回完整批。
        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            # 动态批曾把样本按 token 数重排过，这里用 get_reverse_idx 求出"逆置换"，
            # 把 log_probs 还原成调用方送进来时的原始行顺序（否则和数据对不上号）。
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs, entropys

    # ===============================================================================================
    # update_policy：PPO/GRPO 的"学习"环节——用带优势标注的采样数据更新策略模型参数。
    # 这是本文件最核心的方法，AgentPO 的 focal 加权/不平衡加权开关都在这里生效。
    #
    # 【PPO 损失的大白话解释】
    # PPO 的目标：让"好回答"（优势>0）的生成概率变大、"差回答"（优势<0）的变小，
    # 但每次更新的幅度要被限制住。做法是算"新旧策略概率比" ratio = exp(新logp - 旧logp)：
    #   - ratio > 1 说明新策略比旧策略更爱说这句话；< 1 说明更不爱说。
    #   - 损失 = -min(ratio×优势, clip(ratio, 1-ε, 1+ε)×优势)：
    #     当概率比超出 [1-ε, 1+ε]（如 [0.8, 1.28]）后梯度被"裁剪"成 0——
    #     即"这句话就算再好，一步也不许把概率提太多"，这就是 PPO 稳定训练的秘诀。
    # 【总损失】= PPO 裁剪损失 - entropy_coeff×熵（鼓励输出分布保持随机性、防止过早死板）
    #            + kl_loss_coef×KL 损失（可选：拉住策略别偏离参考模型太远）。
    # ===============================================================================================
    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        """
        【做什么】对本卡分到的一批采样数据执行完整的 PPO/GRPO 参数更新。
        【输入】data（DataProto），关键字段：
            responses/input_ids/attention_mask/position_ids：回答与模型输入三件套；
            old_log_probs：更新前策略的 token 级对数概率（fit 里刚重算的基准）；
            advantages：GRPO 组内归一化后的优势（正=鼓励，负=抑制）；
            ref_log_prob（可选）：参考模型的对数概率，use_kl_loss 时用于 KL 损失；
            uid（non_tensor）：题目编号，不平衡加权按它分组；
            meta_info：temperature（温度）、step_ratio（AgentPO 训练进度）、multi_turn 等。
        【输出】metrics 字典：pg_loss（策略损失）、pg_clipfrac（被裁剪的 token 占比）、
            ppo_kl（新旧策略差异）、entropy（熵）、grad_norm（梯度范数）等监控指标。
        【流程】切 mini-batch → 每个 mini-batch 再切 micro-batch 做梯度累积 →
            前向算新 log_prob → focal 加权调整优势 → PPO 裁剪损失 + 熵损失 + KL 损失 →
            backward 累积梯度 → 一个 mini-batch 做完后裁剪梯度并更新一次参数。
        """
        # make sure we are in training mode
        # train()：切回训练模式（与 compute_log_prob 的 eval() 相对）。
        self.actor_module.train()

        # 从配置便签取：温度；multi_turn=多轮对话模式（AgentPO 单轮协作为 False）；
        # step_ratio=训练进度(0→1)【AgentPO 特有，供 focal/不平衡加权用】；
        # uids=每条回答所属题目的编号（不平衡加权按它分组）。
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        multi_turn = data.meta_info.get("multi_turn", False)
        step_ratio = data.meta_info["step_ratio"]
        uids=data.non_tensor_batch["uid"]
        
        # 挑选更新所需的字段；多轮模式还要 loss_mask（标记哪些轮次的 token 参与损失），
        # 启用 KL 损失则还要参考模型的 ref_log_prob。
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        # 【两级切分的概念】（PPO 论文的经典做法）：
        #   mini-batch：每凑完一个 mini-batch 的梯度就更新一次参数（optimizer.step）；
        #   micro-batch：mini-batch 太大显存放不下，再切小，逐块前向+反向、梯度累加
        #                （梯度累积：多次 backward 的梯度会自动相加），等效于整块一起算。
        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            # 按 ppo_mini_batch_size 切成若干 mini-batch。
            dataloader = batch.split(self.config.ppo_mini_batch_size)

            # 【AgentPO 特有：不平衡加权（use_balance_weight 开关）】
            # 在整批上按题目 uid 算出每条回答的降权系数（多数派对/错样本被降权），
            # 并按与 dataloader 相同的方式切好，供后面每个 mini-batch 取用。
            # 注意：roll_out_num=4 是写死的组大小（应与 rollout.n 一致才正确）；
            # 且在当前代码中，算好的权重后续【并未真正乘进优势或损失】（详见文件末说明）。
            if self.config.use_balance_weight:
                advantages_whole = batch["advantages"]
                unbalance_weight=get_unbalance_weight(uids, advantages_whole,step_ratio,roll_out_num=4,alpha_max=0.5)
                dataloader_unbalance_weight = unbalance_weight.split(self.config.ppo_mini_batch_size)

        # metrics：收集本次更新的监控指标（每个 micro-batch 追加一条，上层再做汇总）。
        # ppo_epochs：同一批采样数据反复训练几遍（PPO 允许安全复用数据，裁剪机制兜底；通常为 1）。
        # 注意：循环变量 data 复用了函数参数名（参数在此已被消费，功能上无碍，但可读性差）。
        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                # 当前 mini-batch（本轮参数更新要"吃完"的数据块）。
                mini_batch = data
        
                # 把 mini-batch 再切成 micro-batch（显存放不下整块，逐小块算、梯度累加）。
                # gradient_accumulation = 梯度累积次数 = mini大小 ÷ micro大小。
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                
                # 动态批模式：按"每微批 token 总数上限"切分（长短句搭配，显存利用更充分），
                # micro_bsz_idx 记录每个微批由哪些行组成（供不平衡权重同步切分）。
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, micro_bsz_idx = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                    # 【AgentPO】把当前 mini-batch 的不平衡降权系数，按微批的行号同步切好，
                    # 存进 micro_batches_unbalance_weight（注意：当前代码后续并未使用它，见文件末说明）。
                    if self.config.use_balance_weight:
                        mini_batch_unbalance_weight = dataloader_unbalance_weight[batch_idx]
                        micro_batches_unbalance_weight=[]
                        for bsz_idx in micro_bsz_idx:
                            unbalance_weight=mini_batch_unbalance_weight[bsz_idx]
                            micro_batches_unbalance_weight.append(unbalance_weight)
 
                else:
                    # 普通模式：按固定条数 ppo_micro_batch_size_per_gpu 切微批；
                    # 不平衡权重（若启用）也按同样大小切好备用。
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)
                    if self.config.use_balance_weight:
                        micro_batches_unbalance_weight=dataloader_unbalance_weight[batch_idx].split(self.config.ppo_micro_batch_size_per_gpu)

                # zero_grad：清空上一轮留下的梯度（PyTorch 的梯度默认是累加的，
                # 每个 mini-batch 开始更新前必须清零；而 micro-batch 之间【不清】，靠累加凑成整块梯度）。
                self.actor_optimizer.zero_grad()

                # ---------------- 内层循环：逐个 micro-batch 前向 + 反向（梯度累加） ----------------
                for mini_id,data in enumerate(micro_batches):
                    # Support all hardwares
                    # 把数据搬到当前 GPU 上（若之前被"卸载(offload)"到 CPU 内存省显存，这里搬回来）。
                    # {**a, **b} 是字典合并写法：把张量部分和非张量部分合成一个普通 dict。
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(torch.cuda.current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(torch.cuda.current_device())  # actor device is cpu when using offload
                    responses = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    # response_mask：标记"回答部分哪些位置是真实 token"（1=参与损失计算，0=填充忽略）。
                    # 多轮对话用专门的 loss_mask（只对本模型该学的轮次计损失）；单轮直接用注意力掩码的回答段。
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    # PPO 更新的两大输入：
                    # old_log_prob = 更新前策略给每个回答 token 打的对数概率（基准，不带梯度）；
                    # advantages   = 每条回答的优势（GRPO 组内归一化的结果，正=鼓励 负=抑制）。
                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]
                    
                    # 损失函数的各项超参数（都来自配置文件）：
                    # clip_ratio(ε)：PPO 裁剪半径——概率比超出 [1-ε, 1+ε] 就不再有梯度；
                    # clip_ratio_low/high：DAPO 的"非对称裁剪"（Clip-Higher）——上下限可分别设置，
                    #   比如放宽上限让低概率 token 有更多提升空间，缓解"熵坍缩/输出趋同"；
                    # clip_ratio_c：双重裁剪的外层上限（防止极端概率比造成损失爆炸，默认 3.0）；
                    # entropy_coeff：熵损失的系数——熵越高模型输出越"敢探索"，该项鼓励保持多样性
                    #   （系数为 0 则不加熵损失）；
                    # loss_agg_mode：把逐 token 损失聚合成标量的方式（如按 token 数取平均）。
                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    ## all return: (bsz, response_length)
                    # calculate_entropy = False
                    # if entropy_coeff != 0:
                    #     calculate_entropy = True

                    # 【带梯度的前向】用"正在更新的策略"重新算一遍每个回答 token 的对数概率
                    # log_prob（新策略的概率；与 old_log_prob 相比即得 PPO 的概率比）。
                    # 与 compute_log_prob 的区别：这里【不套 no_grad】，保留计算图，
                    # 之后 loss.backward() 才能沿它反传梯度。熵固定强制计算（原本只在
                    # entropy_coeff≠0 时才算，被上面的注释行改成了恒 True，用于监控指标）。
                    calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy)

                    # 【AgentPO 特有：focal 加权（use_focal_weight 开关）】
                    # 思想（借鉴目标检测的 focal loss）：让模型把有限的"学习力度"花在刀刃上——
                    # 对自己还没把握的回答多学一点，已经很有把握的少学一点。
                    if self.config.use_focal_weight:
                        # 整句对数概率 = 回答内每个 token 的 log_prob 相加（乘 response_mask
                        # 把填充位清零后再求和，保证填充不参与）。
                        sentence_logps = (log_prob * response_mask).sum(dim=-1)
                        # 按前面 get_resp_weight 的规则算出每条回答的附加权重 alpha（0~0.5，
                        # 把握越低 alpha 越大；随 step_ratio 增大整体淡出）。
                        alpha_resp=get_resp_weight(advantages, sentence_logps, step_ratio, self.config.focal_gamma)
                        # alpha 形状 (bsz,) → 扩成 (bsz, response_len)，与 advantages 同形
                        #（同一行的每个 token 共享同一权重）。
                        alpha_resp_expand=alpha_resp.unsqueeze(1).expand_as(advantages)
                        # 优势放大：advantages ← (1+alpha)×advantages。
                        # 正优势行最多放大 1.5 倍（更用力鼓励没把握的好回答）；
                        # 负优势行同理（更用力压制"模型很有把握却在犯"的错）。
                        advantages=(1+alpha_resp_expand)*advantages
                        # 记录平均权重到监控指标，便于在日志里观察 focal 强度随训练的变化。
                        metrics["actor/focal_weight"] = alpha_resp.mean().detach().item()
                        
                    # 【PPO 裁剪损失】（verl 的 core_algos 实现，公式见 update_policy 前的讲解块）：
                    # 内部先算概率比 ratio = exp(log_prob - old_log_prob)，再取
                    # -min(ratio×adv, clip(ratio)×adv) 并按 response_mask 聚合。
                    # 返回值四个：pg_loss=策略损失（要最小化的主损失）；
                    # pg_clipfrac=被上侧裁剪的 token 占比；pg_clipfrac_lower=被下侧裁剪的占比
                    #（这两个占比过高说明更新步子太大，是重要的健康监控指标）；
                    # ppo_kl=新旧策略的平均 KL 差异（≈0 说明这一步几乎没变）。
                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = compute_policy_loss(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                    )

                    # 【熵损失】agg_loss：把 (bsz, response_len) 的逐 token 熵矩阵按
                    # response_mask 聚合成一个标量。总损失里【减去】熵×系数 = 变相"奖励高熵"，
                    # 鼓励模型保持输出多样性、别过早变得死板（防模式坍缩）。
                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    # 【KL 损失（use_kl_loss 开关，GRPO 系常用）】
                    # KL 散度衡量"当前策略"与"参考模型（冻结的初始模型）"输出分布的差异。
                    # 把它按系数加进总损失 = 一根"缰绳"：策略可以变好，但不许变得离初始模型太远
                    #（防止输出怪话骗奖励、灾难性遗忘）。kl_loss_type 决定 KL 的具体估计公式。
                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=self.config.loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    # 【梯度累积的缩放】一个 mini-batch 被切成多个 micro-batch 分别 backward，
                    # 梯度会累加；为了让"累加结果 = 整个 mini-batch 一起算"的梯度，
                    # 每个微批的损失要除以累积次数（动态批模式下按样本条数占比折算，等价）。
                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    # backward：反向传播——从损失出发，自动微分算出每个参数的梯度并累加到
                    # param.grad 上（此处只累加，不更新参数；更新在 mini-batch 结束时统一做）。
                    loss.backward()

                    # 收集本微批的监控指标：.detach()=摘出计算图，.item()=转成 Python 数字。
                    # （这里把局部变量 data 复用成了"指标字典"，覆盖了循环里的微批数据——
                    #   微批数据已用完所以功能无碍，但命名易误导读者。）
                    data = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                        "actor/entropy": torch.mean(entropy).detach().item(),
                    }
                    # append_to_dict：往 metrics 的每个键对应的列表里追加一条记录。
                    append_to_dict(metrics, data)

                # ---- 微批循环结束：这个 mini-batch 的梯度已累加完整 ----
                # 梯度裁剪 + 优化器更新参数（真正"学到东西"的一步，见 _optimizer_step 注释）。
                grad_norm = self._optimizer_step()
                data = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, data)
        # 全部 mini-batch 更新完毕：再清一次梯度，避免残留影响下一次调用。
        self.actor_optimizer.zero_grad()
        # 返回监控指标（Ray worker 会把它带回 driver，汇入训练日志）。
        return metrics
# =====================================================================================================
# 【注释者附记：阅读本文件时发现的疑似问题（仅记录，未做任何修改）】
# 1) use_balance_weight（不平衡加权）疑似"只算不用"：update_policy 里计算并切分了
#    unbalance_weight / micro_batches_unbalance_weight，但在后续损失计算中从未把它们
#    乘进 advantages 或损失——当前代码下该开关实际不产生任何效果。
# 2) get_unbalance_weight 调用处把组大小写死 roll_out_num=4：若配置 rollout.n ≠ 4，
#    查表档位（cal_unbalance_alpha 的 sequence）会与实际组内对错分布不匹配。
# 3) 配置脚本里出现 use_thres_weight（scripts/train.sh），但本文件（及可见代码）中
#    没有任何读取/使用该开关的逻辑，疑似未实现或遗留在别处。
# 4) metrics["actor/entropy"] 用 torch.mean(entropy) 对全部 token（含填充位）求均值，
#    未按 response_mask 过滤，数值上会被填充位的熵稀释（仅影响监控指标，不影响梯度）。
# =====================================================================================================
