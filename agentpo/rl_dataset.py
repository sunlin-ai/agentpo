# ============================================================================
# rl_dataset.py —— 训练数据集：把"数学题"加工成"协作者模型看到的输入"
# ============================================================================
# 【这个文件做什么】
# 强化学习训练时，模型每一步看到的输入不是裸的题目文本，而是按对话格式
# 组织好、再转成 token 编号的张量。本文件定义的 RLHFCustomDataset 负责：
#   1. 读取 parquet 数据文件（math8k 的难题子集，critic 模式下还带执行者的初始解答 solutions 字段）；
#   2. 按合作模式(cooperation_mode)给每条题目拼装对话消息 messages：
#      - assistant 模式：system="把题目改写得更易懂" + user=题目原文
#      - critic 模式：system="挑出解答中的错误和漏洞" + user=题目+初始解答
#   3. 用 tokenizer 把 messages 变成 input_ids/attention_mask/position_ids张量，交给训练器。
# 也就是说：【协作者模型被训练成什么样，第一站就是这里定义的"考卷"】。
#
# 【名词解释】
# - parquet：一种高效的列式数据文件格式（pandas/大数据生态常用），
#   一行 = 一道题，列包括 problem（题目）、solutions（初始解答）、
#   reward_model.ground_truth（标准答案）等。
# - messages：大模型对话格式，[{'role':'system',...},{'role':'user',...}]，
#   system 设定模型角色/任务，user 是用户输入。
# - chat template（对话模板）：每个模型规定的 messages → 纯文本 的拼接
#   格式（谁的话用什么特殊标记包起来），apply_chat_template 负责套用。
# - token / input_ids：模型不认识文字，只认识编号；tokenizer 把文字切成
#   token 并转成编号序列，input_ids 就是这串编号。
# - attention_mask：与 input_ids 等长的 0/1 序列，1=真实内容，0=填充(pad)。
#   batch 里句子长短不一，短句要补 pad 对齐，模型靠这个掩码忽略填充位。
# - position_ids：每个 token 在序列中的位置编号（模型内部编码顺序用）。
# ============================================================================

import re
import logging
# datasets：HuggingFace 的数据集处理库（读取/过滤/拼接 parquet 等）
import datasets
import random
# verl_F：verl 框架的张量工具集（下面的 postprocess_data 做填充/截断）
import verl.utils.torch_functional as verl_F
# RLHFDataset：verl 自带的通用 RL 数据集基类，本文件的类继承它并覆写关键方法
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.model import compute_position_id_with_mask

logger = logging.getLogger(__name__)

# ---- 【备用/未启用】assistant 模式的另一版系统提示词 ----
# 含义："给下面这道题提供解题提示。"
# 变量名带 _backup 后缀 = 作者留存的备选写法，当前代码没有用到它
# （实际生效的是下面的 prompt_system）。
prompt_system_backup="Provide hint to solve the below problem."

# ---- 【备用/未启用】critic 模式的另一版系统提示词（"严格验证器"风格）----
# 大意：你是一个严格的验证器，只有每一步都有充分理由才算对；
# 只许挑错不许改错；输出格式规定得很细（Summary + 逐条 Verification Log）。
# 同样是 _backup 备选方案，当前代码用的其实是下面更简短的
# verification_system_prompt。字符串内容原样保留，不要在其中插入任何东西。
verification_system_prompt_backup = """You are a rigorous verifier. Judge a solution correct only if every step is fully justified. Solutions with flawed logic, guesses, or gaps are invalid.

Core Rules:
- Verify, do not fix: Do not correct errors or fill gaps.
- Check step-by-step: In the Verification Log, justify each step. Quote it first.

Output Format:
**1. Summary** (First section)  
- **Final Verdict**: One sentence.  
  Examples:  
  - "The solution is correct."  
  - "Invalid due to a Critical Error."  
  - "Viable but has Justification Gaps."  

- **List of Findings** (Bulleted):  
  For each issue:  
  - Location: Quote the key phrase/equation.  
  - Issue: Brief description + type (**Critical Error** or **Justification Gap**).

**2. Detailed Verification Log**  
Step-by-step analysis. For each:  
- Quote the step.  
- Evaluate with justification.

---
*Example Summary:*  
**Final Verdict:** The solution is invalid due to a Critical Error.  
**List of Findings:**  
- **Location:** "From $A > B$ and $C > D$, $A-C > B-D$"  
  - **Issue:** Critical Error, Invalid inequality subtraction.  
- **Location:** "Interchanging limit and integral..."  
  - **Issue:** Justification Gap, No justification for exchange.
"""

# ---- 【生效中】assistant 模式的系统提示词 ----
# 含义："把下面的题目改写得更容易理解。"
# assistant 模式下，协作者的任务不是直接解题，而是把难题"翻译"成
# 更通俗的表述（相当于给执行者递提示），执行者拿着提示去解题。
prompt_system="Rewrite the question below to make it easier to understand."

# ---- 【生效中】critic 模式的系统提示词 ----
# 含义："给定题目和当前解答，分析这份解答，给出简洁、具体的反馈，
# 指出其中的错误、逻辑漏洞或缺失的论证依据。不要重写解答，只挑毛病。"
# critic 模式下，协作者扮演"审稿人"：执行者的初始解答哪里不对，
# 由协作者指出来；随后执行者会拿着这份评语去修正解答（见
# reward_manager_agentpo.py 的 get_solution）。
verification_system_prompt ="""Given a question and its current solution, analyze the solution and provide concise, specific feedback identifying any errors, logical gaps, or missing justifications. 
Do not rewrite the solution, only highlight issues. 
"""

# ============================================================================
# RLHFCustomDataset —— AgentPO 定制版数据集
# ============================================================================
# 继承 verl 的通用 RLHFDataset，只覆写三个方法：
#   _read_files_and_tokenize：读 parquet + 限量 + 过滤超长题目
#   _build_messages：按合作模式拼 system/user 对话（AgentPO 特有的核心改动）
#   __getitem__：取第 item 条数据并完成"文字 → 张量"的全部加工
# 训练脚本 train.sh 通过 data.custom_cls.path/name 两个配置项 告诉 verl："别用你自带的数据集类，用我这个 RLHFCustomDataset"。
class RLHFCustomDataset(RLHFDataset):
    def _read_files_and_tokenize(self):
        """读取全部 parquet 数据文件，合并成一张大表，并做两道预处理：
        ① 训练集限量（dataset_num，方便小规模调试）；② 过滤超长题目。
        """
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            # load_dataset 读 parquet 文件；["train"] 是 HuggingFace 数据集的默认分片名（这里文件本身就是训练数据，不是指训练/测试划分）
            dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            # dataset_num：只保留前 N 条（train.sh 里设 500，即论文用的500 道难题子集）；-1 表示全量。"test" 文件不截断（评测要全跑）。
            if self.config["dataset_num"]!=-1 and "test" not in parquet_file:
                dataframe = dataframe.select(range(self.config["dataset_num"]))
            dataframes.append(dataframe)
        # 多个文件的数据首尾拼接成一张表
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

        # filter out too long prompts
        # 过滤超长题目：把每条数据套上对话模板后数 token 数，
        # 超过 max_prompt_length（train.sh 设 256）的直接丢弃——
        # 太长的题目会挤占回答的长度预算，也拖慢训练。
        if self.filter_overlong_prompts:
            tokenizer = self.tokenizer
            prompt_key = self.prompt_key
            self.dataframe = self.dataframe.filter(
                # apply_chat_template：按模型的对话格式拼文本并转 token；
                # add_generation_prompt=True：末尾补上"轮到助手发言"的引导标记；
                # len(...)：token 个数。num_proc：多进程并行加速过滤。
                lambda doc: len(tokenizer.apply_chat_template(doc[prompt_key], add_generation_prompt=True)) <= self.max_prompt_length,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
            )

            print(f"filter dataset len: {len(self.dataframe)}")

    def _build_messages(self, example: dict):
        """把一条原始数据加工成对话消息 messages（AgentPO 的核心定制点！）。

        参数 example 是数据集里的一行（dict），关键字段：
          - problem：题目文本（prompt_key 配置指向它）
          - solutions：执行者的初始解答列表（critic 模式才用）
        返回 messages：[{'role':'system',...},{'role':'user',...}]，
        这就是"协作者模型开考时看到的考卷"。
        """
        # prompt_key（train.sh 里配的 "problem"）对应的字段值 = 题目文本
        query=example[self.prompt_key]
        if isinstance(query,list):
            # 如果数据里已经存好了完整的 messages 列表（list 形式），直接用
             messages=query
        else:
            # 否则按合作模式现场拼装：
            if self.config["cooperation_mode"]=='critic':
                # ---- critic 模式：协作者要给"题目+初始解答"挑错 ----
                # solution=random.choice(example["solutions"])
                # ↑ 被注释掉的这行说明作者曾考虑随机抽一份初始解答，
                #   最终定稿是固定取第 0 份
                solution=example["solutions"][0]
                # 把列表字段改写成单个字符串存回去——这很重要：
                # 之后 reward_manager_agentpo.py 会从 non_tensor_batch['solutions']
                # 取这个字符串去拼"发给执行者改错"的 prompt
                example['solutions']=solution
                # 协作者看到的 user 消息 = 题目 + 待挑错的解答
                query=f"Question: {query}\n\nCurrent solution: {solution}"
                # 系统提示词 = 上面定义的"挑错不重写"指令
                system_prompt=verification_system_prompt 
            
            elif self.config["cooperation_mode"]=='assistant':
                # ---- assistant 模式：协作者要把题目改写得更易懂 ----
                # user 消息就是题目原文（query 不变），
                # system 提示词 = 上面定义的"改写题目"指令
                system_prompt=prompt_system

            # 组装成标准对话格式：system（角色设定）+ user（题目内容）
            messages=[
                {'role':'system','content':system_prompt},
                {'role':'user','content':query}
            ]

        # ---- 多模态支持（图片/视频题目）----
        # 如果数据里有 <image>/<video> 占位符，把纯文本 content 拆成
        # "文字段+图片段"的结构化列表。本项目全是纯文本数学题，
        # 这段实际不会触发，属于从 verl 基类保留下来的通用能力。
        if self.image_key in example or self.video_key in example:
            for message in messages:
                content = message["content"]
                content_list = []
                for segment in re.split("(<image>|<video>)", content):
                    if segment == "<image>":
                        content_list.append({"type": "image"})
                    elif segment == "<video>":
                        content_list.append({"type": "video"})
                    else:
                        content_list.append({"type": "text", "text": segment})

                message["content"] = content_list

        return messages


    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template

        中文说明：取第 item 条数据，完成"文字 → 训练用张量"的全部加工。
        DataLoader 每要一条数据就调一次本方法。返回的 row_dict 里
        既有原始字段（problem、solutions、reward_model 等，随
        non_tensor_batch 传递），也有加工好的张量字段：
        input_ids / attention_mask / position_ids / raw_prompt_ids。
        """
        # 从数据表里取出第 item 行（一道题的全部原始信息）
        row_dict: dict = self.dataframe[item]
        # 拼对话消息（上面讲过的 AgentPO 核心定制点）
        messages = self._build_messages(row_dict)
        model_inputs = {}

        # ---- 分支一：多模态模型（有 processor 才走，本项目纯文本不会进）----
        if self.processor is not None:
            from verl.utils.dataset.vision_utils import process_image, process_video

            raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            multi_modal_data = {}

            images = None
            if self.image_key in row_dict:
                images = [process_image(image) for image in row_dict.pop(self.image_key)]
                multi_modal_data["image"] = images

            videos = None
            if self.video_key in row_dict:
                videos = [process_video(video) for video in row_dict.pop(self.video_key)]
                multi_modal_data["video"] = [video.numpy() for video in videos]

            model_inputs = self.processor(text=[raw_prompt], images=images, videos=videos, return_tensors="pt")

            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

            if "second_per_grid_ts" in model_inputs:
                model_inputs.pop("second_per_grid_ts")

            # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
            row_dict["multi_modal_data"] = multi_modal_data
            row_dict["multi_modal_inputs"] = dict(model_inputs)

            # second_per_grid_ts isn't used for training, just for mrope
            row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        else:
            # ---- 分支二：纯文本模型（本项目实际走的路）----
            # apply_chat_template：把 messages 按模型的对话格式拼成一整段文本
            # （tokenize=False 表示只要文字，先不转编号）；
            # add_generation_prompt=True：末尾补"该助手说话了"的引导标记，
            # 这样模型生成时才会接着往下写。
            raw_prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            # tokenizer(...)：文本 → token 编号张量。
            # return_tensors="pt" 表示返回 PyTorch 张量；
            # add_special_tokens=False：对话模板已含特殊标记，别重复加。
            model_inputs = self.tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

        # 统一后处理：把 token 序列填充/截断到固定长度 max_prompt_length。
        # left_pad=True（左填充）：pad 补在【前面】、真实内容贴右边——
        # 这是"生成式模型"的惯例，因为模型是从序列最右端接着往下写的。
        # truncation：超长时怎么截（train.sh 配 'left'，即丢开头保结尾）。
        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        # ---- 计算 position_ids（每个 token 的位置编号）----
        # Qwen2-VL 视觉模型用特殊的三维旋转位置编码(mrope)，需要单独算；
        # 本项目是纯文本模型，走 else 分支。
        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            # 常规文本模型：位置编号 = 0,1,2,...，但 pad 位置保持 0
            # （用 attention_mask 乘出来的，pad 不参与位置计数）
            position_ids = compute_position_id_with_mask(attention_mask)

        # [0] 的作用：tokenizer 返回的张量带一层"批量维"（形状 (1, 长度)），
        # 单条数据不需要，用 [0] 脱掉，变成一维 (长度,)
        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        # raw_prompt_ids：不做填充的"裸" token 编号列表。
        # vLLM 生成引擎不用张量格式的输入，直接吃这种列表（逐条处理，自己内部做连续批处理），所以训练器会把这个字段单独传给 rollout。
        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        # 超长时按配置的策略截断（与上面 postprocess_data 的截断相互独立，这里处理的是 raw_prompt_ids 这份副本）
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                # 丢开头、保结尾（train.sh 用的就是 left）
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                # 保开头、丢结尾
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "middle":
                # 保两头、丢中间
                left_half = self.max_prompt_length // 2
                right_half = self.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.truncation == "error":
                # 不截断，直接报错（要求数据必须够短）
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template
        # return_raw_chat=True 时把原始 messages 也带上（某些 rollout 后端要自己套对话模板）；train.sh 里设 False，不生效
        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages
        
        # get prompts with chat template
        # return_full_prompt=True 时带上拼好的完整 prompt 文本（方便打日志看）
        if self.return_full_prompt:
            row_dict["full_prompts"] = raw_prompt # array of strings

        # add index for each prompt
        # 收尾：从 extra_info（数据集附加信息字段）里取样本序号和工具配置。
        # tools_kwargs 是"多轮工具调用"实验用的（如允许模型调计算器），
        # 本项目纯数学推理用不到，缺失时只打个警告。
        index = row_dict.get("extra_info", {}).get("index", 0)
        tools_kwargs = row_dict.get("extra_info", {}).get("tools_kwargs", {})
        need_tools_kwargs = row_dict.get("extra_info", {}).get("need_tools_kwargs", self.need_tools_kwargs)
        if need_tools_kwargs and not tools_kwargs:
            logger.warning("tools_kwargs is empty for index {}, data source: {}", index, row_dict["data_source"])
        row_dict["index"] = index
        row_dict["tools_kwargs"] = tools_kwargs
        # 返回这条数据的全部字段，DataLoader 会把多条拼成一个训练批次
        return row_dict
    
# ============================================================================
# 自测/调试入口：直接 `python rl_dataset.py` 时执行。
# 用 Qwen2.5-Math-7B 的分词器 + math8k 数据建一个 20 条的小数据集，
# 取第一条打印，用来快速检查"数据加工流水线"是否正常。
# 【注意】local_path 和文件路径都是原作者 Linux 机器上的绝对路径
# （/home/sunl/...），直接运行会报"文件不存在"；想在本地试跑，
# 需要先把模型权重和 parquet 数据准备好并改成自己的路径。
# ============================================================================
if __name__ == "__main__":
    from verl.utils import hf_processor, hf_tokenizer
    # 分词器来自哪个模型，数据集加工就得用哪个模型的对话模板
    local_path="/home/sunl/verl_rl/ckpts/Qwen_Qwen2.5-Math-7B"

    # 训练/测试用的 parquet 数据文件（带 solutions 字段的版本，
    # 文件名里的 solutions 表示数据里含执行者的初始解答，critic 模式必需）
    train_files=['data/math8k/math8k_hard_solutions_1000.parquet']
    test_files=['data/math8k/test_solutions.parquet']

    tokenizer = hf_tokenizer(local_path)
    processor = hf_processor(local_path, use_fast=True)
   
    # 手工组装一份最小配置（字段含义与 train.sh 里的 data.* 配置一一对应）：
    config={
        "train_files":train_files,
        "val_files":test_files,
        "train_batch_size":4,
        "max_prompt_length":256,
        "max_response_length":1500,
        "filter_overlong_prompts":True,
        "prompt_key":"problem",
        "truncation":'left',
        "shuffle": True,
        "custom_cls": None,
        "dataset_num":20,
        "cooperation_mode":"critic" # "critic","assistant"
    }
  
    # 注意：这里传的是 test_files（拿测试文件做演示）
    train_dataset = RLHFCustomDataset(
        data_files=test_files,
        tokenizer=tokenizer,
        processor=processor,
        config=config,
    )
    # next(iter(...))：从数据集里取第一条（触发 __getitem__(0)）
    data=next(iter(train_dataset))

    print('data')