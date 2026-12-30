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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""
# =====================================================================================================
# 【文件总览 —— 写给完全没接触过强化学习的读者】
#
# 这是 AgentPO 项目的"训练总指挥"文件：它定义了 RayDAPOTrainer（训练器），
# 负责整个强化学习训练的主循环（fit）和验证（_validate）。
#
# 一、先补几个背景概念（后面的注释会反复用到）：
#
# 1. 什么是强化学习（Reinforcement Learning, RL）？
#    与"背标准答案"（监督学习）不同，RL 是"试错学习"：
#    让模型自己生成回答（这个过程叫 rollout / 采样），再由"奖励函数"给回答打分，
#    分数高的行为被鼓励、分数低的行为被抑制。反复迭代后，模型就学会了生成高分回答。
#
# 2. AgentPO 项目里训练的是谁？
#    两个模型配合解数学题：
#      - "协作者(Collaborator)"：本训练器训练的对象（策略模型 / policy model）。
#        assistant 模式下它负责把题目改写得更易懂、给提示；
#        critic 模式下它负责给执行者的初版解答挑毛病、写评语。
#      - "执行者(Actor)"：固定的外部大模型，通过 OpenAI 兼容 API 调用（见 agentpo/llm_fn.py），
#        负责真正解题。它全程不训练。
#    奖励 = 执行者最终是否答对（对=1，错=0），由 AgentPORewardManager 计算。
#    注意区分名词：本项目论文里的"执行者 Actor"是外部 LLM；而 verl 框架代码里的
#    "actor"（如 actor_rollout_wg）指的是"被训练的策略模型"，即协作者。两处含义不同！
#
# 3. 什么是 PPO / GRPO / DAPO？
#    - PPO（近端策略优化）：经典 RL 算法。核心思想是"每次参数更新的步子别迈太大"，
#      用"裁剪(clip)"机制限制新旧策略的差异，防止模型一步改崩。
#    - GRPO（组相对策略优化）：PPO 的简化版，去掉了单独的"价值网络(critic)"。
#      做法：每道题生成 n 个回答（称为一"组"），用组内奖励的相对高低算"优势(advantage)"——
#      高于组平均的回答优势为正（鼓励），低于组平均的为负（抑制）。
#    - DAPO：GRPO 的改进版（本文件即由开源 verl 框架的 DAPO trainer 改造而来），
#      标志性改进是"动态采样(filter_groups)"：把整组全对或全错的题先扔掉、
#      不够一个训练批就继续生成新题，直到凑够"有学习信号"的样本（详见 fit 内注释）。
#
# 4. 什么是 Ray / vLLM / FSDP？
#    - Ray：分布式计算框架。它把"生成回答、算奖励、更新参数"等重活分派给一组 GPU 工作进程
#      （worker group，代码里常缩写为 _wg）。本文件的训练器运行在"driver（主/指挥）进程"里，
#      自己几乎不做重计算，只负责发号施令、汇总结果、做轻量的优势计算。
#    - vLLM：高效的大模型推理引擎，rollout（批量生成回答）阶段用它来加速。
#    - FSDP：PyTorch 的"完全分片数据并行"，把模型参数切成多片分散到多张 GPU 上省显存。
#
# 5. 什么是 checkpoint（检查点）？
#    即"存档"：把模型权重、优化器状态等保存到磁盘，便于恢复训练或事后加载。
#    本文件特色：按验证集准确率保存 best checkpoint（历史验证表现最好的那一版模型），
#    训练结束时另存 last checkpoint（最后一步的模型）。
#
# 二、本文件相对原版 DAPO trainer 的 AgentPO 特有改动：
#    a) _validate 除了算验证准确率，还额外计算每条回答的"整句概率"和"平均熵"两个指标
#       （熵=模型输出分布的不确定度，见 _validate 内注释）；
#    b) fit 中按验证准确率决定是否保存 best checkpoint（save_checkpoint_file='best'/'last'）；
#    c) 新增 drop_extra_rows 辅助函数：把批大小裁成能被 GPU 数整除；
#    d) fit 中计算 step_ratio（当前步数/总步数，即训练进度 0→1），塞进 batch.meta_info
#       传给策略更新代码（dp_actor.py），用于 focal 加权等"随训练进度调整"的机制。
# =====================================================================================================
# ------------------------------ 依赖导入区（每个 import 是干什么的） ------------------------------
# copy / deepcopy：Python 标准库的"复制"工具；deepcopy 会复制出一份完全独立、互不影响的数据。
# uuid：生成全局唯一的随机编号字符串；本文件用它给每道题发一个"uid 身份证"，
#       这样同一道题采样出的 n 个回答就能凭 uid 归到同一组（GRPO 组内比较需要）。
# defaultdict：带默认值的字典——访问不存在的键时自动创建默认值（如空列表），代码更简洁。
# pprint：pretty-print，把复杂的字典/指标打印得整齐易读。
# numpy (np)：科学数值计算库；torch：PyTorch 深度学习框架（张量 tensor = 多维数组，可放 GPU 上算）。
# tqdm：在终端显示训练进度条。
# verl：本项目所基于的开源 RL 训练框架。DataProto 是 verl 的标准数据容器，
#       可理解为"一个能同时装 张量(batch)、numpy 数组(non_tensor_batch)、
#       杂项配置(meta_info) 的带元数据箱子"，训练全流程的数据都装在它里面传递。
# metric_utils：verl 提供的指标统计工具（数据指标、耗时指标、吞吐量指标等）。
# ray_trainer：verl 原版 PPO 训练器所在模块，这里导入：
#       AdvantageEstimator（优势估计算法的枚举，如 GRPO/REMAX）、RayPPOTrainer（父类）、
#       _timer（分段计时器，统计每一步耗时）、apply_kl_penalty（在奖励里扣 KL 惩罚）、
#       compute_advantage（根据奖励计算"优势 advantage"，见 fit 内注释）。
# pad_dataproto_to_divisor / unpad_dataproto：把一个批"补齐/还原"到指定数的整数倍——
#       因为分布式计算要把数据平均分给每张 GPU，行数必须能被 GPU 数整除。
# =====================================================================================================
import copy
import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint

import numpy as np
import torch
from tqdm import tqdm

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.ray_trainer import AdvantageEstimator, RayPPOTrainer, _timer, apply_kl_penalty, compute_advantage
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto


# -----------------------------------------------------------------------------------------------------
# 辅助函数：从一批数据中取出"回答(response)部分"的长度与掩码信息，供统计指标使用。
# -----------------------------------------------------------------------------------------------------
def _compute_response_info(batch):
    """
    【做什么】从一批（batch）数据里，提取"回答部分"的掩码与真实长度。

    背景知识：RL 训练中每条数据是"题目(prompt) + 回答(response)"拼接成的完整 token 序列。
    - token：文本被分词器(tokenizer)切成的最小单位（一个词或子词），模型按 token 逐个生成；
    - attention_mask（注意力掩码）：与序列等长的 0/1 向量，1 表示"这是真实 token"，
      0 表示"这是填充(padding)"——因为一句话长短不一，短句要补无意义的填充 token，
      才能把整批数据拼成规整的矩形张量做批量计算；
    - 本项目的数据布局：序列的【后 response_length 列】是回答，【前面的列】是题目。

    输入：batch（DataProto，需含 'responses' 与 'attention_mask' 两个张量）
    输出：一个字典，含三项（形状中 bsz = 批内样本条数）：
        - response_mask：回答部分的 0/1 掩码，形状 (bsz, response_length)；
        - prompt_length：每条题目的真实 token 数，形状 (bsz,)；
        - response_length：每条回答的真实 token 数（不含填充），形状 (bsz,)。
    为什么需要：后面统计"回答长度的均值/最大/最小/截断比例"、以及"只对真实 token 求平均"时都要用它。
    """
    # responses 张量最后一维的大小 = 回答部分的"最大列数"（含填充）。
    response_length = batch.batch['responses'].shape[-1]

    # attention_mask 形状是 (bsz, 题目长+回答长)。
    # 去掉最后 response_length 列 → 题目部分的掩码；只留最后 response_length 列 → 回答部分的掩码。
    prompt_mask = batch.batch['attention_mask'][:, :-response_length]
    response_mask = batch.batch['attention_mask'][:, -response_length:]

    # 对每行的掩码求和 = 该行"真实 token"的个数；.float() 转成浮点数便于后续求均值。
    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()  # (batch_size,)

    return dict(
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length,
    )

# -----------------------------------------------------------------------------------------------------
# 辅助函数（AgentPO 新增）：随机丢弃多余的行，使批大小能被 world_size 整除。
#
# 为什么需要它？——分布式计算的"整除"要求：
# world_size（世界大小）= 参与计算的 GPU 总数。数据并行时，一批数据要被【平均切】给每张 GPU，
# 所以行数必须是 world_size 的整数倍。验证阶段算"整句概率/熵"前，样本数不一定恰好整除，
# 就先用本函数随机扔掉最少数量的行（例如 101 行、8 卡 → 扔 5 行剩 96 行）。
#
# 输入：data（DataProto，只用它的行数信息）；world_size（GPU 数，正整数）。
# 输出：mask —— 长度为行数、dtype=bool 的一维张量；True=保留该行，False=丢弃该行。
#       调用方随后用 data.subset(mask)（原地操作）真正完成筛选。
# -----------------------------------------------------------------------------------------------------
def drop_extra_rows(data, world_size):
    """
    Ensures the batch size of a TensorDict is divisible by world_size.
    If not, randomly drops the minimal number of extra rows.

    Args:
        td (TensorDict): The input TensorDict after filtering.
        remainder (int): The number of extra rows to drop if the batch size is not divisible.
    Returns:
        mask (torch.BoolTensor): A mask indicating which rows to keep.
    """

    # 【中文解释】第 1 步：算出"要丢几行"。
    # batch_size = 当前批的行数（样本条数）；% 是取余数运算。
    # 例：101 % 8 = 5 → 丢 5 行剩 96 行即可被 8 张 GPU 均分；若本来就整除则余 0，一行不丢。
    # Compute the number of extra rows to drop
    batch_size = data.batch.batch_size[0]
    num_to_drop = batch_size % world_size  # Drop the least amount to make it divisible

    # 【中文解释】第 2 步：随机挑出要丢弃的行号。
    # torch.randperm(n) 生成 0..n-1 的一个随机排列（相当于把行号洗牌），取前 num_to_drop 个。
    # "随机"丢弃（而不是固定丢最后几行）是为了避免系统性地总是抛弃某几条样本。
    # Randomly select `num_to_drop` indices to remove
    drop_indices = torch.randperm(batch_size)[:num_to_drop]  # Shuffle and pick indices

    # 【中文解释】第 3 步：生成"保留掩码"：先全部置 True（保留），再把抽中的行号改成 False（丢弃）。
    # Create a mask to keep only non-dropped indices
    mask = torch.ones(batch_size, dtype=torch.bool)
    mask[drop_indices] = False  # Mark indices for dropping

    # 返回布尔掩码；调用方随后执行 data.subset(mask) 原地删掉这些行。
    return mask


# =====================================================================================================
# 训练器主类：RayDAPOTrainer
#
# 它继承自 verl 框架的 RayPPOTrainer（原版 PPO 训练器），只【重写】了两个方法：
#   - _validate()：在验证集上评估模型（AgentPO 版额外算"整句概率"和"熵"两个指标）；
#   - fit()：整个训练主循环（AgentPO 版增加了 best/last checkpoint 保存、step_ratio 传递等）。
# 其余能力（初始化模型 worker、加载/保存 checkpoint、数据加载器等）都直接复用父类。
#
# 运行位置：如类内 docstring 所说，本类运行在 driver（主控）进程里——它像"包工头"，
# 通过 RPC（远程过程调用）指挥各个 GPU 上的 worker 干活：
#   self.actor_rollout_wg → 管"策略模型"（被训练的协作者）的 worker 组，
#       既能用 vLLM 生成回答（generate_sequences），又能算对数概率（compute_log_prob）、
#       还能做参数更新（update_actor，内部实现见同目录 dp_actor.py）；
#   self.ref_policy_wg   → "参考模型"worker 组：一份冻结的初始模型副本，用来算 KL 散度
#       （KL 散度=衡量两个概率分布差异的指标；RL 里用它防止策略跑得离初始模型太远而"胡言乱语"）；
#   self.rm_wg / self.critic_wg → 奖励模型 / 价值网络的 worker 组（AgentPO 配置下通常不用）。
# =====================================================================================================
class RayDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """
    def _validate(self):
        """
        【做什么】在验证集（模型没拿来训练过的题目）上评估当前模型，返回指标字典。
        验证流程：对每道验证题，让当前策略模型（协作者）用【贪心解码】生成回答
        （do_sample=False：每步都选概率最大的 token，即"最稳妥"的输出，保证结果可复现），
        然后走与训练完全相同的奖励链路打分（协作者输出 → 拼 prompt 调执行者 API 解题 →
        判断 \boxed 答案的数学等价性 → 0/1 分数），最后按数据来源分组求平均。

        【AgentPO 特有】除了准确率(test_score)，还额外计算两个"模型状态"指标：
        - 整句概率 prob = exp(回答中所有 token 的 log_prob 之和)：
            log_prob（对数概率）= 模型对"自己写出的这个 token"打的信心分（取了对数）。
            所有 token 的 log_prob 相加 = 整句话的对数概率，再取指数 exp 还原成 0~1 的概率。
            它反映模型对自己整条回答有多自信：训练崩了或过度自信时该值会异常。
        - 熵 entropy：模型在每个位置上输出概率分布的"不确定度"。
            熵高=模型还在犹豫、输出多样；熵低=模型非常笃定。RL 训练中熵骤降往往是
            "模式坍缩"（只会重复一种套路）的前兆，所以监控它很有用。

        【输入】无显式参数；使用 self.val_dataloader（验证集加载器）、self.tokenizer
        （分词器：负责文字↔token 编号互转）、self.actor_rollout_wg 等成员。
        【输出】metric_dict 字典：键如 'val/test_score/<数据来源>'（平均准确率）、
        'val/test_prob/...'（平均整句概率）、'val/test_entropy/...'（平均熵）、
        'val/response_length/*'（回答长度统计）。若奖励是"模型打分型"则直接返回 {}。
        """
        # 导入 transformers 的 AutoConfig：读取模型目录下的配置文件（不加载权重，很轻量），
        # 目的是拿到 model_type，判断是不是 Qwen3 系列模型（生成时要走 Qwen3 的特殊分支）。
        from transformers import AutoConfig
        model_path = self.config.actor_rollout_ref.model.path
        actor_model_config = AutoConfig.from_pretrained(model_path)
        # 四个列表：按验证集分块(batch)逐块收集结果，循环结束后再拼接统一统计。
        # reward_tensor_lst —— 每块的奖励张量（0/1 分数）；
        # data_source_lst   —— 每块样本的"数据来源"标签（如某数据集名），用于分组统计；
        # prob_lst          —— 每块的整句概率（AgentPO 特有指标）；
        # entropy_lst       —— 每块的平均熵（AgentPO 特有指标）。
        reward_tensor_lst = []
        data_source_lst = []
        prob_lst = []
        entropy_lst = []

        # Lists to collect samples for the table
        # 下面三个列表收集"题目原文/模型回答/得分"的样例，之后可写入日志表格供人工查看。
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        # 遍历验证集的每个分块（val_dataloader 每次吐出若干道题）。
        for test_data in self.val_dataloader:
            # 把 dataloader 吐出的原始 dict 包装成 DataProto（verl 的标准数据容器），方便后续统一操作。
            test_batch = DataProto.from_single_dict(test_data)

            # 验证只支持"规则打分"（程序抽 \boxed 答案 + 数学等价判断）。
            # 若启用了"奖励模型"（另训一个模型来打分）且该数据标注为 model 风格打分，则跳过验证返回空字典。
            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch['reward_model']['style'] == 'model':
                return {}
            
            # Store original inputs
            # 保存题目原文（用于日志展示）：input_ids 是题目的 token 编号序列（文字早已被
            # tokenizer 转成整数编号，模型只认识数字）；decode 把编号还原成人能读的文本，
            # skip_special_tokens=True 表示跳过 </s>、<pad> 之类的特殊控制符号。
            input_ids = test_batch.batch['input_ids']
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            # pop = "取出并移交"：把【生成回答所需的字段】从 test_batch 里拿出来，
            # 单独装成 test_gen_batch（生成专用批），其余字段（如标准答案、数据来源）留在
            # test_batch 里，之后打分时再用。取出的字段含义：
            #   input_ids/attention_mask/position_ids：token 编号 / 有效位掩码 / 位置编号（模型输入的三件套）；
            #   raw_prompt_ids：题目的原始 token 序列（生成引擎 vLLM 直接用它）；
            #   multi_modal_*：图片等多模态输入（AgentPO 只做纯文本数学题，走 else 分支）。
            if 'multi_modal_inputs' in test_batch.non_tensor_batch.keys():
                test_gen_batch = test_batch.pop(
                    batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                    non_tensor_batch_keys=['raw_prompt_ids', 'multi_modal_data', 'multi_modal_inputs'],
                )
            else:
                test_gen_batch = test_batch.pop(
                    batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                    non_tensor_batch_keys=['raw_prompt_ids'],
                )

            # meta_info = 随批数据一起发给 GPU worker 的"配置便签"，指导本次生成怎么做：
            #   eos_token_id：结束符编号，模型生成到它就停笔；
            #   pad_token_id：填充符编号，用于补齐长短不一的序列；
            #   recompute_log_prob=False：生成后不要求 worker 顺手重算对数概率（后面单独算）；
            #   do_sample=False：不随机采样 → 贪心解码（每步都选概率最大的 token），
            #                    保证每次验证结果一致、可复现（训练时则是 True，需要多样性）；
            #   validate=True：告诉下游"现在是验证模式"（奖励链路等可据此调整行为）；
            #   qwen3：是否为 Qwen3 系列模型（其对话模板/生成细节不同，需专门适配）。
            test_gen_batch.meta_info = {
                'eos_token_id': self.tokenizer.eos_token_id,
                'pad_token_id': self.tokenizer.pad_token_id,
                'recompute_log_prob': False,
                'do_sample': False,
                'validate': True,
                'qwen3': True if actor_model_config.model_type == "qwen3" else False
            }

            # pad to be divisible by dp_size
            # 三步走：①补齐 → ②生成 → ③拆掉补齐。
            # ① 把行数补到 GPU 数(world_size)的整数倍（分布式要求平均分数据），记住补了几行(pad_size)；
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            # ② 命令 worker 组批量生成回答：内部用 vLLM 推理引擎加速，每张 GPU 各处理一份。
            #    对 AgentPO：这里生成的是【协作者】的输出（改写后的题目 / 对解答的评语）。
            test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            # unpad
            # ③ 把第①步补进去的多余行原样删掉，恢复真实样本数。
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
            print('validation generation end')
            # test_gen_batch = test_gen_batch.union(test_output_gen_batch)
            # x = DataProto(batch=test_output_gen_batch.batch, non_tensor_batch=test_output_gen_batch.non_tensor_batch, meta_info=test_output_gen_batch.meta_info)
            # To compute log prob, we need to make validation set size divisible by world size, therefore we may need to drop extra rows
            # 【AgentPO 特有段落：计算整句概率 prob 与熵 entropy】
            # compute_log_prob 也要把数据均分给每张 GPU，行数必须整除 world_size，
            # 所以先深拷贝一份生成结果 x（不动后面打分要用的原始数据），
            # 随机丢掉多余行后，让 worker 用【当前策略模型】重算回答中每个 token 的
            # log_prob（对数概率=模型对自己写出该 token 的信心，取了对数）和 entropy（熵）。
            x = copy.deepcopy(test_output_gen_batch)
            x = DataProto(batch=x.batch, non_tensor_batch=x.non_tensor_batch, meta_info=x.meta_info)
            # 在配置便签上打开"顺便返回熵"开关（worker 看到它才会计算并返回 entropys 字段）。
            x.meta_info['return_entropy'] = True
            # 生成"保留掩码"（True=保留），并原地筛掉多余行。
            mask = drop_extra_rows(x, world_size=self.actor_rollout_wg.world_size)
            x.subset(mask)
            print(f"Subset from {test_output_gen_batch.batch.batch_size[0]} to {x.batch.batch_size[0]} for calculation of entropy")
            assert isinstance(x, DataProto), type(x)
            # 命令 worker 前向计算（只推理、不更新参数），返回每个 token 的 log_prob 和熵。
            output = self.actor_rollout_wg.compute_log_prob(data=x)
            # 生成结果批和原始题目批也用同一个 mask 筛选，保证三者行数一一对应。
            test_output_gen_batch.subset(mask)
            test_batch.subset(mask)
            log_prob = output.batch['old_log_probs']  # (bsz, response_length)
            entropy = output.batch['entropys']
            # 取回答部分的掩码：attention_mask 的最后 response_length 列（前面是题目部分）。
            responses = test_output_gen_batch.batch['responses']
            response_length = responses.size(1)
            attention_mask = test_output_gen_batch.batch['attention_mask']
            response_mask = attention_mask[:, -response_length:]
            # masked_mean = "只对真实 token（掩码为 1 的位置）求平均"：把每条回答的熵
            # 压缩成一个数（该回答的平均熵），填充位不参与，避免拉低结果。
            entropy = verl_F.masked_mean(entropy, response_mask, axis=1)
            # 整句概率：所有 token 的 log_prob 相加 = 整句的对数概率，exp(取指数)还原成 0~1 概率。
            # .cpu().tolist()：搬回 CPU 内存并转成 Python 列表，方便收集。
            # （注意：这里 sum 未按 response_mask 过滤填充位，见文件级"疑似问题"说明。）
            prob = torch.exp(log_prob.sum(dim=-1)).cpu().tolist()  # (bsz, )
            prob_lst.append(prob)
            entropy_lst.append(entropy)

            # Store generated outputs
            # 把生成的回答（token 编号）解码回文本，收集起来供日志表格展示。
            output_ids = test_output_gen_batch.batch['responses']
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            # union = "合并两箱数据"：把题目批（含标准答案等）和生成结果批（含回答）合成一批，
            # 这样奖励函数能同时拿到"题目 + 标准答案 + 协作者回答"来打分。
            test_batch = test_batch.union(test_output_gen_batch)
            # 用前面的辅助函数取出回答长度等信息（用于后面的长度统计指标）。
            response_info = _compute_response_info(test_batch)
            response_length = response_info['response_length']
            max_response_length = test_batch.batch['responses'].shape[-1]

            # evaluate using reward_function
            # 【核心打分步骤】val_reward_fn 是验证用奖励函数。AgentPO 的完整奖励链路：
            #   解码协作者输出 → 按 cooperation_mode 拼出给执行者的 prompt
            #   （assistant：改写题/提示+原题；critic：原题+初版解答+评语）
            #   → 调执行者（外部大模型）的 OpenAI 兼容 API 得到解答
            #   → 从解答中抽取 \boxed{...} 里的最终答案 → 用 math_verify 做数学等价判断
            #   → 对=1 / 错=0。返回形状 (bsz, response_length) 的张量，
            #   分数放在每条回答【最后一个有效 token】的位置上（其余位置为 0）。
            # 因为要逐条调用外部大模型 API，这一步通常也是验证中最耗时的。
            print("Computing val rewards starts")
            reward_tensor = self.val_reward_fn(test_batch)
            print("Computing val rewards ends")

            # Store scores
            # 每条回答的得分 = 对该行所有位置求和（分数只在最后一个有效 token 上，求和即取出它）。
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            # 收集本块的奖励张量与数据来源标签（没有标签就统一记为 'unknown'）。
            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))

        # ============================ 循环结束：汇总所有验证分块的结果 ============================
        # 把收集到的"题目/回答/得分"样例写进日志后端（如 wandb 的表格），方便人工抽查模型答得怎么样。
        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # cat/concatenate = 把各分块的结果沿第 0 维拼接成完整数组。
        # reward_tensor.sum(-1)：每行求和取出"最后一个有效 token"上的分数 → 每条样本的总奖励（0 或 1）。
        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        probs = np.concatenate(prob_lst, axis=0)
        entropies = np.concatenate(entropy_lst, axis=0)

        # evaluate test_score based on data source
        # 按"数据来源"分组统计（验证集可能混合了多个数据集，分开看各自的准确率更有意义）。
        # 三个字典：来源名 → 该来源下所有样本的 [奖励 / 整句概率 / 熵] 列表。
        data_source_reward = {}
        data_source_prob = {}
        data_source_entropy = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
                data_source_prob[data_source] = []
                data_source_entropy[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())
            data_source_prob[data_source].append(probs[i])
            data_source_entropy[data_source].append(entropies[i])

        # 组装要上报的指标字典。np.mean = 求平均值。
        # test_score 就是"验证准确率"（0/1 分数的平均值），fit 里靠它决定是否保存 best checkpoint；
        # test_prob / test_entropy 是 AgentPO 额外监控的两个健康指标（含义见 _validate 的 docstring）。
        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'val/test_score/{data_source}'] = np.mean(rewards)
            metric_dict[f'val/test_prob/{data_source}'] = np.mean(data_source_prob[data_source])
            metric_dict[f'val/test_entropy/{data_source}'] = np.mean(data_source_entropy[data_source])
        # 回答长度统计：均值/最大/最小，以及"截断比例"clip_ratio——
        # 回答长度恰好等于上限的样本占比（这些回答很可能是被强行掐断的，占比过高说明
        # 最大长度设小了或模型啰嗦）。注意：这几个值只来自【最后一个验证分块】（循环变量残留）。
        metric_dict.update({
            'val/response_length/mean':
                torch.mean(response_length).detach().item(),
            'val/response_length/max':
                torch.max(response_length).detach().item(),
            'val/response_length/min':
                torch.min(response_length).detach().item(),
            'val/response_length/clip_ratio':
                torch.mean(torch.eq(response_length, max_response_length).float()).detach().item()
        })

        # 返回全部验证指标（键 → 数值），由 fit 上报到日志并用于 best checkpoint 判断。
        return metric_dict

    # ===============================================================================================
    # fit：整个训练的主循环（本文件最核心的函数）。
    #
    # 一个训练步(step)的完整数据流（DAPO/GRPO 式流程）：
    #   ① 取一批题目 → ② 策略模型(协作者)对每题生成 n 个回答（rollout 采样，vLLM 加速）
    #   → ③ 奖励函数打分（AgentPO：调执行者 API 解题 → 判对错 → 0/1 奖励）
    #   → ④ 动态采样 filter_groups：丢掉"整组全对/全错"的题（这类题组内奖励方差为 0，
    #      GRPO 算出的优势全为 0，没有学习信号），不够一批就回到①继续生成，凑够为止
    #   → ⑤ 重算 old_log_probs（旧策略下每个 token 的对数概率，PPO 更新公式的分母基准）
    #   → ⑥ （可选）算参考模型的 ref_log_prob（用于 KL 惩罚）
    #   → ⑦ compute_advantage：GRPO 组内归一化算优势 advantage
    #      （advantage = 该回答比"同题其他回答的平均水平"好多少，是 RL 里"鼓励/抑制"的力度）
    #   → ⑧ update_actor：把数据发给 GPU worker，按 PPO 裁剪目标更新策略模型参数
    #      （AgentPO 特有：meta_info 里带 step_ratio 训练进度，供 focal 加权使用）
    #   → ⑨ 定期验证；若验证准确率创新高 → 保存 best checkpoint；最后一步 → 保存 last checkpoint
    #   → ⑩ 汇总指标上报日志，步数 +1，进入下一步。
    # ===============================================================================================
    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        # OmegaConf：读取/管理 YAML 配置文件的库；Tracking：verl 的实验日志记录器，
        # 可把指标同时发到 wandb / tensorboard / 控制台等后端，方便画曲线盯训练。
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        # 创建日志记录器：project_name/experiment_name 是实验的项目名与本次实验名。
        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        # global_steps：全局训练步计数器（第几个训练步），从 0 开始。
        self.global_steps = 0

        # load checkpoint before doing anything
        # 尝试从磁盘恢复之前的"存档"（断点续训）：有存档就接着练，没有就从初始模型开始。
        # 恢复后 global_steps 也会被更新为存档时的步数。
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        # 训练开始前先做一次验证（val_before_train，默认 True）：得到"训练前基线"，
        # 之后每次验证的准确率都和它对比才能看出训练有没有效果。
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            # 断言验证指标非空（若返回 {} 说明验证配置有问题，直接报错终止）。
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            # val_only=True 表示"只评估不训练"（比如只想看某个 checkpoint 的分数），评完直接返回。
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        # 终端进度条：total_training_steps 是总步数（父类初始化时已按 数据量/批大小/轮数 算好）。
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        # 记录"最后一次验证"的指标，训练全部结束时打印用。
        last_val_metrics = None

        # timing_raw：各阶段耗时统计字典（defaultdict(float)：新键自动从 0.0 开始累加）。
        timing_raw = defaultdict(float)
        # batch：动态采样(filter_groups)开启时的"攒批缓冲区"——凑不够一个训练批就先攒着。
        batch = None
        # num_prompt_in_batch：攒批缓冲区里已有多少道"有效题"（通过筛选的题）。
        num_prompt_in_batch = 0
        # num_gen_batches：为了凑一个训练批，已经生成过多少轮数据（防止无限生成，见后面）。
        num_gen_batches = 0

        # 【AgentPO 特有】best checkpoint 相关状态：
        # best_acc = 历史最高验证准确率（初始 0）；do_save = "这一步是否需要保存 best 存档"的标记。
        best_acc=0
        do_save=False

        # ---------------------------- 主训练循环开始 ----------------------------
        # 外层：epoch（轮）= 把整个训练数据集完整过一遍；total_epochs 由配置决定。
        for epoch in range(self.config.trainer.total_epochs):
            # 内层：每次从 dataloader 取一小批题目（train_batch_size 道题）。
            for batch_dict in self.train_dataloader:
                # metrics：本步的监控指标字典（损失、耗时、奖励等），最后统一上报日志。
                metrics = {}

                # 包装成 DataProto 数据容器；num_gen_batches 计数"又生成了一轮数据"。
                new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                num_gen_batches += 1
                # pop those keys for generation
                # 与验证时同理：把"生成所需字段"弹出为 gen_batch（题目批），
                # 其余字段（标准答案、数据来源等）留在 new_batch，等打完分再用。
                if "multi_modal_inputs" in new_batch.non_tensor_batch.keys():
                    gen_batch = new_batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "multi_modal_inputs"],
                    )
                else:
                    gen_batch = new_batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids"],
                    )

                # 是否已到最后一个训练步（到了就要收尾：验证、存 last 存档、退出循环）。
                is_last_step = self.global_steps >= self.total_training_steps
                # 【AgentPO 特有】step_ratio = 训练进度（0→1 之间的小数，如 第50步/共200步=0.25）。
                # 它会随 batch.meta_info 一路传给 dp_actor.py 的策略更新代码：
                # focal 加权里用它做权重的下限（训练越靠后，允许的降权越强），
                # 不平衡加权里用它做权重上限 1-step_ratio（训练后期对不平衡组的惩罚逐渐收紧）。
                step_ratio=self.global_steps/self.total_training_steps

                # _timer("step", ...)：上下文管理器计时器，统计这一整步的耗时（其余 _timer 同理分段计时）。
                with _timer("step", timing_raw):
                    # generate a batch
                    # ② rollout 采样：命令策略模型（协作者）对每道题生成回答。
                    #    训练时用随机采样（do_sample 默认 True）以产生多样的回答，
                    #    实际执行在 GPU worker 上、由 vLLM 引擎加速。
                    with _timer("gen", timing_raw):
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)

                    # ReMax 是一种别的优势估计方法：额外用"贪心解码"生成一条基线回答来对比。
                    # AgentPO 用的是 GRPO/DAPO，不会进入这个分支（保留自 verl 原代码）。
                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            new_batch = new_batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(new_batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            new_batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    # 给每道题发一个全局唯一编号 uid（uuid 随机字符串）。
                    # 作用：马上要把每道题复制 n 份（对应 n 个回答），复制后靠 uid 才能认出
                    # "哪 n 条回答来自同一道题"——GRPO 组内比较、动态采样筛选、不平衡加权都靠它分组。
                    new_batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object)
                    # repeat to align with repeated responses in rollout
                    # 把题目批复制 rollout.n 份（n=每题采样几个回答，GRPO 的"组大小"）。
                    # interleave=True 表示排列成 题1,题1,...,题1,题2,题2,...（同题的 n 份相邻），
                    # 与生成结果的排列顺序对齐。
                    new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    # 合并"题目信息"与"生成结果"（回答的 token、掩码等），得到完整的采样批。
                    new_batch = new_batch.union(gen_batch_output)

                    # ③ 奖励计算阶段（AgentPO 的核心链路，和 _validate 里那次调用相同）：
                    #    协作者的回答 → 拼 prompt → 调执行者(外部大模型) API 解题 → 判对错 → 0/1 分数。
                    with _timer("reward", timing_raw):
                        # compute scores. Support both model and function-based.
                        # We first compute the scores using reward model. Then, we call reward_fn to combine
                        # the results from reward model and rule-based results.
                        # use_rm：是否用"训练出来的奖励模型"打分。AgentPO 用规则打分（数学等价判断），
                        # 此处通常为 False，跳过。
                        if self.use_rm:
                            # we first compute reward model score
                            reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                            new_batch = new_batch.union(reward_tensor)

                        # we combine with rule-based rm
                        # AgentPO 的 self.reward_fn 即 AgentPORewardManager：
                        # 返回 reward_tensor（形状 (bsz, response_length) 的"token 级分数"张量——
                        # 整条回答的 0/1 总分被放在最后一个有效 token 的位置上，其余位置为 0；
                        # 这是 verl 的标准约定，后续求和即得每条回答的总分）。
                        # 优先尝试 return_dict=True 的调用方式，顺便拿"额外信息"
                        # （如执行者的解答文本、判分细节），失败则退回普通调用。
                        reward_extra_infos_dict: dict[str, list]
                        try:
                            reward_result = self.reward_fn(new_batch, return_dict=True)
                            reward_tensor = reward_result["reward_tensor"]
                            reward_extra_infos_dict = reward_result["reward_extra_info"]
                        except Exception as e:
                            print(f"Error in reward_fn: {e}")
                            reward_tensor = self.reward_fn(new_batch)
                            reward_extra_infos_dict = {}

                        # 存入 batch，键名 token_level_scores = "token 级原始得分"。
                        new_batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        # 额外信息也挂到 non_tensor_batch 上（numpy 数组形式），便于日志与调试。
                        if reward_extra_infos_dict:
                            new_batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        # KL 惩罚：若开启 use_kl_in_reward，就在奖励里直接扣分——
                        # 当前策略与"参考模型"(冻结的初始模型)的输出分布差得越远，扣得越多，
                        # 防止模型为了骗奖励而输出跑偏的文本。KL 散度=两个概率分布的差异度量。
                        # AgentPO 一般走 else 分支：token_level_rewards（真正用于训练的奖励）
                        # 就等于原始得分，不加 KL 惩罚（KL 约束改在损失函数里做，见 dp_actor.py）。
                        if self.config.algorithm.use_kl_in_reward:
                            new_batch, kl_metrics = apply_kl_penalty(new_batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)  # TODO: This will be cleared if we use multiple genenration batches
                        else:
                            new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

                    # ④ 动态采样（filter_groups，DAPO 的招牌改进）：
                    # 不开启 → 本批直接作为训练批；开启 → 先筛选再"攒批"，逻辑见下方逐行注释。
                    if not self.config.algorithm.filter_groups.enable:
                        batch = new_batch
                    else:  # NOTE: When prompts after filtering is less than train batch size,
                        # we skip to the next generation batch
                        # 【为什么筛选？】GRPO 的优势=组内相对好坏。如果一道题的 n 个回答
                        # 全对或全错（组内奖励一模一样），优势全为 0，这道题对本步更新毫无贡献，
                        # 白白浪费算力。动态采样把这类"无信号"的题扔掉，只留有区分度的题，
                        # 不够一个训练批就 continue 回去再生成一轮，直到凑够为止。
                        # metric_name：按什么指标衡量"组内有没有区分度"（通常 seq_final_reward）。
                        metric_name = self.config.algorithm.filter_groups.metric
                        if metric_name == "seq_final_reward":
                            # Turn to numpy for easier filtering
                            # 每条回答的"序列级奖励" = token 级奖励按行求和（分数在最后一个 token 上，求和即取出）。
                            new_batch.non_tensor_batch["seq_final_reward"] = new_batch.batch["token_level_rewards"].sum(dim=-1).numpy()
                        elif metric_name == "seq_reward":
                            new_batch.non_tensor_batch["seq_reward"] = new_batch.batch["token_level_scores"].sum(dim=-1).numpy()

                        # Collect the sequence reward for each trajectory
                        # 按题目 uid 分组收集奖励：uid → 该题 n 条回答的奖励列表。
                        # （trajectory/轨迹 = 一条完整的"题目→回答"样本。）
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, metric_val in zip(new_batch.non_tensor_batch["uid"], new_batch.non_tensor_batch[metric_name]):
                            prompt_uid2metric_vals[uid].append(metric_val)

                        # np.std = 标准差（衡量一组数的离散程度）：全对或全错 → 标准差为 0。
                        prompt_uid2metric_std = {}
                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                        # 保留"标准差>0"（组内有对有错、有学习信号）的题。
                        kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
                        # 累计已攒下的"有效题数"。
                        num_prompt_in_batch += len(kept_prompt_uids)

                        # 找出属于被保留题目的所有行的下标（一题 n 行，要么全留要么全扔）。
                        kept_traj_idxs = []
                        for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if traj_from_prompt_uid in kept_prompt_uids:
                                kept_traj_idxs.append(idx)

                        # 按下标筛掉被扔的行，然后并入"攒批缓冲区" batch（首次直接赋值，之后拼接）。
                        new_batch = new_batch[kept_traj_idxs]
                        batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                        # prompt_bsz = 一个训练步需要的题目数（train_batch_size）。
                        prompt_bsz = self.config.data.train_batch_size
                        if num_prompt_in_batch < prompt_bsz:
                            # 还没攒够 → 打印提示；若生成轮数未超上限(max_num_gen_batches)，
                            # continue 跳回内层循环开头再生成一轮新题（本步不做任何更新）；
                            # 超上限则抛错（通常是题目太难/太简单导致大批被筛掉）。
                            print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                            max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                            if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                print(f"{num_gen_batches=}. Keep generating...")
                                continue
                            else:
                                raise ValueError(f"{num_gen_batches=} >= {max_num_gen_batches=}." + " Generated too many. Please check if your data are too difficult." + " You could also try set max_num_gen_batches=0 to enable endless trials.")
                        else:
                            # Align the batch
                            # 攒够了 → 截取前 traj_bsz 条轨迹（= 题目数 × 每题回答数 n），
                            # 保证训练批大小整齐（多余的部分丢弃）。
                            traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                            batch = batch[:traj_bsz]

                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    # 负载均衡：把"长短搭配"重新洗牌，使每张 GPU 分到的【有效 token 总数】差不多，
                    # 避免某张卡分到一堆长句而拖慢全体（木桶效应）。注意这会打乱批内顺序，
                    # 所以必须放在"按 uid 分组"的操作都完成之后（GRPO 分组靠 uid 不靠行序，安全）。
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    # 每行的有效 token 数（attention_mask 求和），worker 用它做 token 级的损失归一。
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    # 【AgentPO 特有】把训练进度 step_ratio 塞进 meta_info，随批数据一起传给
                    # dp_actor.py 的 update_policy（focal 加权、不平衡加权都要用它）。
                    batch.meta_info["step_ratio"]=step_ratio

                    # recompute old_log_probs
                    # ⑤ 重算"旧策略对数概率"：让当前策略模型对刚生成的回答再前向一遍，
                    # 得到每个 token 的 log_prob。为什么生成时不直接带回？因为生成用的是 vLLM
                    # 推理引擎，数值精度与训练用的 FSDP 模型略有差异；PPO 的更新公式需要一个
                    # 与训练模型口径一致的"旧概率"作基准（重要性采样比的分母），所以单独重算。
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        batch = batch.union(old_log_prob)

                    # ⑥ 若启用参考模型：用【冻结的初始模型】也算一遍 log_prob（ref_log_prob），
                    # 供 KL 惩罚/KL 损失使用（防止策略偏离初始模型太远）。
                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    # 价值网络(critic)：PPO 原版用另一个网络预估"这条回答预计能拿多少分"来计算优势。
                    # GRPO/DAPO 不需要它（用组内平均代替），AgentPO 配置下 use_critic=False，跳过。
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    # ⑦ 计算优势(advantage)——RL 更新信号的核心，在 driver 进程上轻量完成。
                    # GRPO 的做法：同一道题的 n 条回答为一组，
                    #   优势 = (该回答的奖励 - 组内平均奖励) / 组内标准差（norm_adv_by_std_in_grpo=True 时）。
                    # 直觉：比"同题兄弟"答得好的 → 优势为正 → 提高其生成概率；答得差的 → 压低。
                    # gamma/lam 是折扣因子（GRPO 场景下基本不起作用，保留自 PPO 通用接口）。
                    with _timer("adv", timing_raw):
                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                        )

                    # update critic
                    # GRPO/DAPO 无价值网络，use_critic=False，跳过。
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    # critic_warmup：前若干步只训练价值网络、不动策略（PPO 的预热技巧）。
                    # GRPO 下 critic_warmup=0，恒成立 → 每步都更新策略。
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        # ⑧ 真正的"学习"发生在这里：把整批数据（含 old_log_probs、advantages、
                        # step_ratio 等）发给 GPU worker，执行 PPO 裁剪损失 + 可选熵损失/KL 损失，
                        # 反向传播并更新策略模型（协作者）参数。
                        # 单卡上的具体实现见同目录 dp_actor.py 的 update_policy（含 AgentPO 的
                        # focal 加权 / 不平衡加权等特有逻辑）。
                        with _timer("update_actor", timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        # reduce_metrics：把各 GPU 上报的指标列表做平均/汇总，并入本步指标。
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # validate
                    # ⑨ 定期验证：test_freq=每隔多少步验证一次；最后一步(is_last_step)必验。
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)
                        # 【AgentPO 特有：挑出验证准确率】
                        # 从指标字典里找键以 'val/test_score' 开头的那一项（即准确率）。
                        # 注意：列表推导里的 k 会覆盖外层的 key 变量名（写法不严谨但结果正确）；
                        # 且若 val_metrics 为空字典（如奖励模型风格提前 return {}），这里会 IndexError。
                        key = 'val/test_score'
                        acc = [v for k, v in val_metrics.items() if k.startswith(key)][0]
                        # 准确率创历史新高 → 更新 best_acc 并打上"需要存档"标记。
                        if acc > best_acc:
                            best_acc=acc
                            do_save=True

                    # 保存 checkpoint（存档）：
                    # do_save=True（刚创新高）→ 存为 "best"（历史最佳模型，事后部署/评测首选）；
                    # is_last_step（训练结束）→ 存为 "last"（最后一步的模型，兼作断点续训）。
                    if do_save or is_last_step:
                        save_checkpoint_file='last' if is_last_step else "best"
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint(save_checkpoint_file)
                        do_save=False

                # collect metrics
                # ⑩ 收尾：汇总本步各类监控指标——
                # 数据指标（奖励均值、回答长度、KL 等）、耗时指标（各阶段用时）、
                # 吞吐指标（每秒处理多少 token，与 GPU 数 n_gpus 有关）。
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                timing_raw = defaultdict(float)  # clear timing

                # 记录"本步总共生成了几轮数据"（动态采样攒批时可能 >1，反映筛选的浪费程度）。
                metrics["train/num_gen_batches"] = num_gen_batches
                # 清空攒批状态，为下一步做准备。
                batch = None
                num_prompt_in_batch = 0
                num_gen_batches = 0

                # TODO: make a canonical logger that supports various backend
                # 把所有指标上报日志后端（wandb/tensorboard 等），step 为当前全局步数。
                logger.log(data=metrics, step=self.global_steps)

                # 训练结束：打印最后一次验证指标，关闭进度条，直接返回（fit 结束）。
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # 未结束：进度条走一格，全局步数 +1，回到循环开头处理下一批题目。
                progress_bar.update(1)
                self.global_steps += 1
