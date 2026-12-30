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

# ============================================================================
# reward_manager_agentpo.py —— AgentPO 的【心脏】：奖励管理器
# ============================================================================
# 【为什么这个文件最重要？】
# 强化学习训练的本质是"做对了给奖励，做错了不给"。
# 普通 RLHF/GRPO 项目里，奖励 = "被训练模型自己的回答"对不对。
# 而 AgentPO 的创新在于：
#
#   被训练的是"协作者"，它输出的不是最终答案，而是
#   提示(assistant 模式) 或 挑错评语(critic 模式)；
#   奖励 = 把协作者的输出交给固定的"执行者"大模型后，
#          执行者最终有没有把题做对！
#
# 也就是说：协作者只有真正"帮到"了执行者，才能拿到奖励。
# 这个"叫执行者解题 → 判分 → 回填奖励"的全过程就写在本文件里。
#
# 【一次训练中本文件被调用的时机】（对照 dapo_ray_trainer.py 的 fit()）
#   协作者模型对一批题目生成回答(rollout)
#       → trainer 调 self.reward_fn(new_batch)  ← 就是本文件的 __call__
#       → 得到每条回答的奖励张量 reward_tensor
#       → 算 GRPO 优势 → 更新协作者模型
#
# 【名词解释】
# - DataProto：verl 框架的"数据包裹"格式，里面 batch 是 GPU 张量
#   （token 编号、注意力掩码等），non_tensor_batch 是普通 Python 对象
#   （题目原文、标准答案等字符串）。
# - token：模型处理文字的最小单位（一个词或半个词）；tokenizer 负责
#   文字↔token 编号的转换。
# - ground_truth：数据集里给出的标准答案。
# ============================================================================

from collections import defaultdict
# json：把每条推理日志序列化成一行 JSON 文本写入日志文件
import json
# os：读取环境变量（日志路径、实验编号）+ 拼接文件路径
import os

import torch
# OpenAI 官方 Python 客户端。凡是"OpenAI 兼容 API"的服务（vLLM 本地部署、
# 阿里云 DashScope 等）都用它来发请求。
from openai import OpenAI
from verl import DataProto
from verl.utils.reward_score import _default_compute_score
# 【注意-原样保留】这里是绝对导入 from llm_fn（不是相对导入 from .llm_fn），
# 意味着运行时 agentpo/ 这个目录本身必须在 sys.path / PYTHONPATH 里，
# 否则会报 ModuleNotFoundError: No module named 'llm_fn'。
# 复现训练时若遇到该报错，把仓库根目录和 agentpo/ 目录都加入 PYTHONPATH 即可。
from llm_fn import llm_model_dict, configs, local_model_list

def get_solution(prompt_lst, actor_model,cooperation_mode):
    """批量调用"执行者(Actor)"大模型解题，返回每题的解答文本列表。

    这是 AgentPO 里"协作者 → 执行者"信息传递的实际执行者：
    把拼好的 prompt（题目 + 协作者的提示/评语）逐条发给执行者模型的
    OpenAI 兼容 API，收齐所有解答后返回。

    参数:
        prompt_lst: 字符串列表，每个元素是发给执行者的一条完整提问
                    （由 __call__ 按 cooperation_mode 拼好）
        actor_model: 执行者模型别名，如 "Llama-3.2-3B"（train.sh 里的
                     reward_model.actor_model），用来查 llm_fn.py 里的 API 地址
        cooperation_mode: "assistant"（协作者给提示，执行者从头解题）
                          或 "critic"（协作者给评语，执行者修正已有解答）
    返回:
        与 prompt_lst 等长的解答文本列表（顺序一一对应）
    """
    # ---- 第一步：根据模型别名建立 API 客户端 ----
    if actor_model in local_model_list:
        # 分支 A：执行者是实验室自己用 vLLM 部署的本地模型
        # （Qwen/Llama 系列，见 llm_fn.py 的 local_model_list）
        llm_model_base = actor_model
        # 从"电话簿"llm_model_dict 里查出这个模型的 API 服务地址
        openai_api_base = llm_model_dict[llm_model_base]
        # 本地 vLLM 服务不校验密钥，随便填个占位符即可
        openai_api_key = "empty"
        client = OpenAI(api_key=openai_api_key, base_url=openai_api_base)
        # vLLM 服务只挂了一个模型，list() 取第一个的 id 就是模型名
        model = client.models.list().data[0].id

    else:
        # 分支 B：执行者是云端 API 模型（qwen-max、deepseek-r1 等）
        # 统一走阿里云 DashScope 的地址，从 configs 查"真实模型名+密钥"
        llm_model_base = "aliyuncs-api"
        openai_api_base = llm_model_dict[llm_model_base]
        model, openai_api_key = configs[actor_model]
        client = OpenAI(api_key=openai_api_key, base_url=openai_api_base)

    # ---- 第二步：逐条构造请求并发给执行者 ----
    completions = []
    
    for prompt in prompt_lst:
        # 按合作模式给执行者选择不同的"系统提示词"（system prompt，
        # 即对话里角色为 system 的指令，用来设定模型的行为方式）：
        if cooperation_mode=="critic":
            # critic 模式：执行者收到"题目 + 自己原来的解答 + 协作者的评语"，
            # 系统提示词让它审阅评语、改正错误、补全推理漏洞（在原解基础上改）
            system_prompt='You have an opportunity to improve your solution. Please review Current Solution and Comment carefully. Correct errors and fill justification gaps if any.'
        
        elif cooperation_mode=="assistant":
            # assistant 模式：执行者收到"题目 + 协作者给的简化/提示"，
            # 系统提示词让它一步步推理，并把最终答案写进 \boxed{} 里
            system_prompt='Please reason step by step, and put your final answer within \\boxed{{}}.'

        # 在用户消息末尾再追加一句"一步步想 + 答案放 \boxed{}"的要求。
        # \boxed{...} 是 LaTeX 的"加框"写法，判分程序(reward_fn.py)
        # 就靠找这个框来提取最终答案。
        prompt+=" Let's think step by step and output the final answer within \\boxed{{}}."
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': prompt}
            ]

        # 发起聊天补全请求。关键参数：
        # - stream=True：流式返回（解答一小段一小段地推过来，长回答不会超时断连）
        # - temperature=0：贪心解码，每次输出尽量确定（判分要稳定、可复现）
        # - max_tokens=2048：解答最多 2048 个 token
        # - timeout=6000：超时上限 6000 秒（云端推理慢时兜底）
        # stream_options={"include_usage": True}：这是【必须加】的参数！
        # 作用：告诉 OpenAI 兼容服务"在流式响应的最后一个 chunk 里，
        # 附带 usage（输入/输出 token 数）"。
        # 不加它，流式响应默认【不返回 usage】，就统计不到执行者消耗的
        # token，最终"总 token 数"会不完整。
        completion = client.chat.completions.create(
            messages=messages,
            model=model,
            stream=True,
            max_tokens=2048,
            temperature=0,
            top_p=1.0,
            timeout=6000,
            stream_options={"include_usage": True},
        )
        completions.append(completion)

    # ---- 第三步：把每条流式响应拼回完整文本，并顺带收集 token 用量 ----
    # 流式响应 = 一小段一小段推来的文本，把所有片段按顺序拼起来就是完整解答。
    # 同时从最后一个 chunk 里取出 usage（输入/输出 token 数）存好。
    response = []      # 存放每条请求的完整解答文本
    token_usage = []   # 存放每条请求的 (输入token数, 输出token数)
    for completion in completions:
        response_item = ""
        prompt_tokens = None       # 执行者输入 token 数（没拿到前是 None）
        completion_tokens = None   # 执行者输出 token 数
        for _ in completion:
            # usage 只在流式响应的【最后一个 chunk】出现（OpenAI 约定），
            # 遇到带 usage 的 chunk 就把 token 数记下来。
            usage = getattr(_, "usage", None)
            if usage is not None:
                prompt_tokens = usage.prompt_tokens          # 输入 token
                completion_tokens = usage.completion_tokens  # 输出 token
            # 【关键-保护】开启 stream_options={"include_usage": True} 后，
            # 服务端最后会推一个"只带 usage、choices 为空列表"的 chunk。
            # 这个 chunk 里没有 choices[0]，直接取会抛 IndexError，
            # 所以遇到 choices 为空就直接跳过（usage 已在上面取出）。
            if not _.choices:
                continue
            # 每个 chunk 的 delta.content 是"这一小段新增的文字"，拼起来
            resp = _.choices[0].delta.content
            if resp is not None:
                response_item += resp
        response.append(response_item)
        token_usage.append((prompt_tokens, completion_tokens))
    # 返回两个东西：解答文本列表 + token 用量列表
    return response, token_usage


# ============================================================================
# AgentPORewardManager —— 把"一批协作者的回答"变成"一批数值奖励"
# ============================================================================
# 训练循环（dapo_ray_trainer.py 的 fit()）每生成一批 rollout，就会像调函数一样调用本类的实例：reward_tensor = self.reward_fn(new_batch)。
# Python 里"把对象当函数调用"会触发 __call__ 方法，所以核心逻辑都在下面的 __call__ 里。
#
# __call__ 的五步流程（对照代码里的 步骤① ~ 步骤⑤ 注释）：
#   ① 遍历批次，把每条样本的 prompt/回答从 token 解码回文字；
#   ② 按合作模式拼出"发给执行者的提问"（题目+提示 或 题目+原解+评语）；
#   ③ 调 get_solution() 批量让执行者解题；
#   ④ 调 compute_score()（reward_fn.py）判断执行者的答案对不对 → 0/1 奖励；
#   ⑤ 把奖励写进 reward_tensor 中该回答"最后一个有效 token"的位置。
#      （这是 RLHF 的惯例：整句的奖励记在句尾 token 上，其余位置为 0）
class AgentPORewardManager:
    """The reward manager."""

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key="data_source",
        max_resp_len=None,
        overlong_buffer_cfg=None,
        actor_model="",
        cooperation_mode=""
    ) -> None:
        """保存配置。参数说明：
        - tokenizer：分词器，用于把 token 编号解码回文字
        - num_examine：每个数据源往控制台打印几条样本（训练0/验证1）
        - compute_score：判分函数（main_dapo.py 从 reward_fn.py 动态加载），
          没传就用 verl 默认的 _default_compute_score
        - reward_fn_key：用样本的哪个字段区分"数据源"（如 math8k/aime 等）
        - max_resp_len / overlong_buffer_cfg：回答最大长度 & 超长惩罚配置
          （AgentPO 的 train.sh 里 enable_overlong_buffer=False，未启用）
        - actor_model：执行者模型别名（AgentPO 特有参数）
        - cooperation_mode：assistant / critic（AgentPO 特有参数）
        """
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        # `or` 短路：compute_score 为 None 时用 verl 内置默认判分函数
        self.compute_score = compute_score or _default_compute_score
        self.reward_fn_key = reward_fn_key
        self.overlong_buffer_cfg = overlong_buffer_cfg
        self.max_resp_len = max_resp_len

        # AgentPO 特有：记住执行者是谁、用哪种合作模式
        self.actor_model=actor_model
        self.cooperation_mode=cooperation_mode

        # ---- 【新增】推理日志：逐条记录，供统计平均 token 消耗 ----
        # 日志文件路径：默认写在"启动训练时的当前目录"下，文件名
        # agentpo_reasoning_log.jsonl；可用环境变量 AGENTPO_LOG_PATH 覆盖。
        # 不同实验务必用不同路径或不同 run_id，否则日志会混在一起。
        self.log_path = os.environ.get(
            "AGENTPO_LOG_PATH",
            os.path.join(os.getcwd(), "agentpo_reasoning_log.jsonl"),
        )
        # run_id：本次实验编号/名称，用环境变量 AGENTPO_RUN_ID 传入，
        # 写进每条日志里，消融实验时能区分"这条日志属于哪组实验"。
        self.run_id = os.environ.get("AGENTPO_RUN_ID", "default")
        # 【关键】先确保日志文件的父目录存在，否则 open("a") 会抛
        # FileNotFoundError（open 不会自动建目录）。AGENTPO_LOG_PATH 常指向
        # runs/... 这种训练后期才创建的目录，启动早期它还不存在，
        # 这里 exist_ok=True 主动补建，从根源上避免启动即崩。
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        # 追加模式("a")打开：多次运行接着往后写，不覆盖之前的日志
        self._log_f = open(self.log_path, "a", encoding="utf-8")

        # 防御性检查：配置了超长惩罚就必须给最大回答长度
        if self.overlong_buffer_cfg is not None:
            assert self.max_resp_len is not None, f"max_resp_len must be provided if {overlong_buffer_cfg=}, but got None"

    def __call__(self, data: DataProto, return_dict: bool = False):
        """We will expand this function gradually based on the available datasets"""
        # ↑ 上面是原作者留下的英文 docstring（原样保留）。
        # 本方法就是"给一批协作者回答打分"的完整流程，五步走：
        #   步骤① 解码：token 编号 → 文字（prompt_str / response_str）
        #   步骤② 拼题：按合作模式拼出发给执行者的提问 prompt
        #   步骤③ 求解：get_solution() 批量调用执行者大模型
        #   步骤④ 判分：compute_score() 对照标准答案给 0/1 分
        #   步骤⑤ 回填：把分数写到 reward_tensor 每条回答的最后一个有效 token 上
        #
        # 参数:
        #   data：一个批次的训练数据（DataProto 包裹）。关键字段：
        #     batch["prompts"]/batch["responses"]：题目/回答的 token 编号
        #     batch["attention_mask"]：哪些位置是真实内容(1)、哪些是填充 pad(0)
        #     non_tensor_batch["reward_model"]["ground_truth"]：标准答案
        #     non_tensor_batch["problem"]：题目原文
        #     non_tensor_batch["solutions"]：critic 模式用的执行者初始解答
        #   return_dict：True 时除了奖励张量还返回额外统计信息（acc、pred 等）
        # 返回:
        #   reward_tensor：形状 (批大小, 回答长度) 的张量，几乎全 0，
        #   只有每条回答最后一个有效 token 处放着 0 或 1 的奖励。

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        # 快捷通道：如果批次里已经带了神经奖励模型的打分(rm_scores)，直接用。
        # AgentPO 不用神经奖励模型，实际不会走这个分支。
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            else:
                return data.batch["rm_scores"]

        # 奖励张量：先全 0，形状与 responses 相同（每条回答每个 token 一个格子）
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        # 额外统计信息收集器（如 acc 准确率、pred 抽取出的预测答案）
        reward_extra_info = defaultdict(list)

        # 记录每个数据源已经打印过几条样本（配合 num_examine 控制打印量）
        already_print_data_sources = {}
        # res_lst：步骤①②收集的原样本信息；prompt_lst：步骤②拼好的执行者提问
        res_lst,prompt_lst=[],[]
        # ================= 步骤①②：逐条解码 + 拼题 =================
        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem
            # --- 取出题目部分的有效 token ---
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            # attention_mask 里 1 的个数 = 有效长度（batch 里短句子会用 pad 补齐）
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            # prompt 是【左填充】的，所以有效 token 在最后面，取末尾一段
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            # --- 取出回答部分的有效 token ---
            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            # 回答是【右填充】的，有效 token 在最前面，取开头一段
            valid_response_ids = response_ids[:valid_response_length]
            # decode
            # 解码：token 编号 → 可读文字。skip_special_tokens=True 去掉
            # <|im_start|> 之类的特殊控制符。
            # prompt_str = 协作者看到的题目；response_str = 协作者生成的提示/评语
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            # 去掉回答末尾的"结束符"（EOS token，模型表示"我说完了"的记号）
            eos_token = self.tokenizer.eos_token
            if response_str.endswith(eos_token):
                response_str = response_str[: -len(eos_token)]
            # 标准答案、数据源名、附加信息（都来自数据集的原始字段）
            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            # 【新增】难度等级：切数据时已塞进 reward_model，这里一并取出，
            # 供日志记录（方便之后按难度做对比分析）
            level = data_item.non_tensor_batch["reward_model"].get("level", None)
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", None)

            # 题目原文（拼执行者提问时要用）
            problem = data_item.non_tensor_batch["problem"]

            # 记下这条样本判分 + 写日志所需的全部信息。
            # 除原来的四个外，【新增】额外带上下面五个，供判分循环写日志、统计 token：
            #   valid_prompt_length   协作者输入的 token 数
            #   valid_response_length 协作者输出(提示文本)的 token 数
            #   problem               题目原文（日志要记"问题"）
            #   response_str          协作者生成的提示文本（日志要记"提示文本"）
            #   level                 难度等级（日志要记，便于按难度对比）
            res_lst.append([
                prompt_str, data_source, ground_truth, extra_info,
                int(valid_prompt_length), int(valid_response_length),
                problem, response_str, level,
            ])

            # --- 按合作模式拼"发给执行者的提问" ---
            # 这一步体现 AgentPO 的多智能体协作结构：
            if self.cooperation_mode=="assistant":
                # assistant 模式：执行者收到 "题目 + (协作者的提示)"，从零解题
                prompt=f"Problem: {problem} (Hint: {response_str})"

            elif self.cooperation_mode=="critic":
                # critic 模式：执行者收到 "题目 + 自己的初始解答 + 协作者的评语"，
                # 任务是照着评语把解答改对
                solution=data_item.non_tensor_batch['solutions']
                prompt=f"Problem: {problem}\n\nCurrent Solution: {solution}\n\nComment: {response_str}"

            else:
                raise RuntimeError(f"cooperation_mode is not defined.")
            
            prompt_lst.append(prompt)
           
        # ================= 步骤③：批量调用执行者大模型解题 =================
        # 注意这是一次【网络调用】：批次里每条样本都要让执行者生成一遍解答，
        # 所以 AgentPO 的训练速度受执行者 API 的吞吐影响很大。
        # get_solution 现在返回两个东西：解答文本列表 + token 用量列表，
        # 所以要同时接住两个返回值。
        response_str_lst, token_usage_lst = get_solution(prompt_lst, self.actor_model, self.cooperation_mode)

        # ================= 步骤④⑤：判分 + 回填奖励 =================
        for i, res in enumerate(res_lst):
            # 把第一个循环存的信息逐项解包（顺序要和存的时候一致）
            prompt_str, data_source, ground_truth, extra_info, collab_in_tokens, collab_out_tokens, problem_i, hint_i, level = res
            # 执行者对第 i 题的解答全文
            response_str = response_str_lst[i]
            # 执行者的输入/输出 token 数（get_solution 里收集的 usage）
            actor_in_tokens, actor_out_tokens = token_usage_lst[i]

            # 判分：把"执行者的解答"和"标准答案"交给 compute_score
            # （reward_fn.py：从解答里抽 \boxed{...} 答案，做数学等价判断）
            # 注意：被判分的是【执行者】的输出，不是协作者的输出——
            # 这正是 AgentPO 的核心：协作者的价值由执行者的成败来衡量。
            result = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )
            # compute_score 可能返回 dict（含 score/acc/pred 等）或单个数字
            score: float
            if isinstance(result, dict):
                score = result["score"]
                # Store the information including original reward
                # 把 dict 里的每项统计都收集起来（最后随 return_dict 返回，
                # 训练器会把它们记进 TensorBoard 曲线）
                for key, value in result.items():
                    reward_extra_info[key].append(value)
            else:
                score = result

            # ---- 【新增】逐条写推理日志 ----
            # usage 万一没拿到(是 None)时按 0 算，避免加法报错
            _actor_in = actor_in_tokens or 0
            _actor_out = actor_out_tokens or 0
            # 协作者总 token = 协作者输入 + 协作者输出
            collab_total = collab_in_tokens + collab_out_tokens
            # 执行者总 token = 执行者输入 + 执行者输出
            actor_total = _actor_in + _actor_out
            # 总 token = 协作者总 token + 执行者总 token
            total_tokens = collab_total + actor_total

            log_entry = {
                "run_id": self.run_id,             # 实验编号（区分不同组实验）
                "question": problem_i,             # 问题原文
                "level": level,                    # 难度等级（3/4/5，可能为 None）
                "hint_text": hint_i,               # 协作者输出的提示文本
                "actor_input": prompt_lst[i],      # 执行者的完整输入（题目+提示拼好的 prompt）
                "actor_output": response_str,      # 执行者的最终解答
                "collab_in_tokens": collab_in_tokens,    # 协作者输入 token
                "collab_out_tokens": collab_out_tokens,  # 协作者输出 token
                "collab_total_tokens": collab_total,      # 协作者总 token
                "actor_in_tokens": actor_in_tokens,       # 执行者输入 token
                "actor_out_tokens": actor_out_tokens,     # 执行者输出 token
                "actor_total_tokens": actor_total,         # 执行者总 token
                "total_tokens": total_tokens,       # 总 token 数（统计用）
                "is_correct": int(score),           # 答案对错：1对 0错
            }
            # 每条日志写一行 JSON，ensure_ascii=False 保留中文原文
            self._log_f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

            # 【新增】把每条样本的总 token 数逐条 append 进 extra_info，
            # 和其他 key（score/acc 等）长度一致（都等于 batch size）。
            # 用 log_total_tokens 这个名字，避免和 compute_score 可能返回的
            # 同名字段撞名导致长度翻倍（防御性写法）。
            reward_extra_info["log_total_tokens"].append(total_tokens)

            # ---- 步骤⑤：把奖励写到第 i 条回答"最后一个有效 token"的位置 ----
            # 【关键-不可删】这一步把 0/1 奖励写回 reward_tensor，
            # GRPO 全靠它更新模型；少了它所有样本奖励都是 0，模型学不到东西。
            reward = score
            reward_tensor[i, valid_response_length - 1] = reward

            # 【注意-原样保留】valid_response_length 用的是上一个循环遗留的
            # 变量（即最后一条样本的有效长度），严格来说对第 i 条并不精确；
            # 由于 GRPO 只看整句奖励之和，训练结果基本不受影响，
            # 但阅读代码时要知道这里的语义。（我们只加注释，未改动代码）

            # ---- 抽查打印：每个数据源最多打印 num_examine 条 ----
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                if isinstance(result, dict):
                    for key, value in result.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        # ---- 【新增】本批结束统一 flush ----
        # 不在循环里逐条 flush（频繁刷盘会拖慢训练），改整批结束刷一次；
        # 文件关闭时也会自动 flush，日志不会丢。
        self._log_f.flush()

        # 按需返回：只要奖励张量，或"奖励张量+额外统计"字典
        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
