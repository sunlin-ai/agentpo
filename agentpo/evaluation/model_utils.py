"""
https://github.com/allenai/open-instruct
"""
# ============================================================================
# 【文件总览】本文件是数学评测流水线的"HuggingFace 后端"工具集，改造自 AllenAI
# 的 open-instruct 项目。它提供三类能力：
#   1) load_hf_lm_and_tokenizer：把一个训练好的语言模型 checkpoint（检查点，
#      即保存在磁盘上的模型权重文件）连同它的 tokenizer（分词器，负责把文字
#      切成模型能读懂的数字 id、再把数字还原成文字）一起加载进显存；
#   2) 三个 StoppingCriteria（停止准则）类：控制模型"生成到什么时候停下来"，
#      比如续写内容里一出现某个关键词就停止；
#   3) generate_completions：把一大批 prompt（提示词）分批喂给模型做续写，
#      并把"模型新生成的部分"从输出里剥出来返回。
#
# 【谁在用它】evaluation/math_eval.py、math_inference.py、math_eval_promptpo.py、
# math_eval_debug.py：当推理后端不是 vLLM 而是普通 HuggingFace transformers 时，
# 就调用这里的 load_hf_lm_and_tokenizer + generate_completions。
#
# 【关于"多卡分发"】本文件没有直接编写 accelerate 代码；多卡切分是靠
# transformers 的 device_map 参数（内部由 HuggingFace accelerate 库实现）完成的：
# device_map="auto" 表示让 accelerate 自动决定模型每一层放到哪块 GPU（或 CPU 内存）
# 上，这样单卡放不下的大模型也能加载起来。
# ============================================================================
import torch
import tqdm
from transformers import StoppingCriteria, StoppingCriteriaList


# ----------------------------------------------------------------------------
# StoppingCriteria 是 transformers 提供的"生成停止判断器"基类：model.generate()
# 每生成一个新 token（词元，模型处理文字的最小单位）就会调用一次它的 __call__，
# 返回 True 表示"可以停止生成了"。下面三个类是三种不同的停止判断实现。
# ----------------------------------------------------------------------------
class KeywordsStoppingCriteria(StoppingCriteria):
    """按"关键词字符串"判断停止的准则（本项目实际启用的版本）。

    做什么：为批次里每条序列累积"已生成的 token"，逐步解码回文字；只要解码出
    的文字里出现了任意一个关键词（如 "---"、连续换行），就认为该序列应该停止。
    输入：keywords_str —— 关键词"字符串"列表（注意：调用处的参数名沿用了
    stop_id_sequences 这种 token-id 风格的名字，但实际传进来的是普通字符串）；
    tokenizer —— 用来把 token id 解码回文字的分词器。
    为什么按文字匹配而不按 token id 匹配：同一段文字在不同上下文里可能被切成
    不同的 token 序列，按 id 精确匹配容易漏判；解码成文字后做子串匹配更稳。
    """
    def __init__(self, keywords_str, tokenizer):
        StoppingCriteria.__init__(self)
        # current_context：为批次里每条序列单独维护的"已生成 token id 缓冲区"，
        # 首次调用 __call__ 时才按批次大小初始化（见下）。
        self.current_context = []
        self.tokenizer = tokenizer
        self.keywords_str = keywords_str
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        # 每生成一个新 token，transformers 就调用一次本函数。
        # input_ids：形状 [批大小, 当前总长度] 的张量，即"prompt + 已生成部分"的全部 token id。
        if len(self.current_context) == 0:
            # 第一次调用：为批次里的每条序列各开一个空列表，用来累积它新生成的 token。
            self.current_context = [[] for _ in range(input_ids.shape[0])]

        # self.current_context.append(input_ids[0][-1].item())
        # 逐条序列检查：把最新生成的 token 追加进缓冲区，解码成文字，
        # 再看文字里是否包含任意一个停止关键词。
        sequences_should_be_stopped = []
        for i in range(input_ids.shape[0]):
            # 取第 i 条序列"最后一个"（也就是刚生成的）token id。
            _id = input_ids[i][-1].item()
            self.current_context[i].append(_id)
            # 把该序列累积的"新生成部分"解码回文字（只解码生成段，不含 prompt）。
            current_context = self.tokenizer.decode(self.current_context[i])
            should_be_stopped = False
            for word in self.keywords_str:
                # 只要出现任一关键词（例如 "---"），这条序列就应该停止。
                if word in current_context:
                    should_be_stopped = True
                    break
            sequences_should_be_stopped.append(should_be_stopped)
        # 注意：返回的是 all(...)，即"批内所有序列都该停"时才整体停止。
        # generate 是按批同步推进的，一条没停整批就得继续生成，所以先停的序列
        # 输出里可能仍残留停止词——generate_completions 会在解码后再清理一次。
        return all(sequences_should_be_stopped)


class KeyWordsCriteriaTrunc(StoppingCriteria):
    """按"token id 序列"判断停止的准则之二（当前代码里未启用，仅作备选）。

    做什么：不看文字，直接比较 token id——先跳过 prompt 部分（前 prompt_length
    个 token），再在"新生成段"里从后往前找是否出现了某个停止 token id 序列。
    输入：stop_id_sequences —— 停止序列的列表，形如 [[id1, id2], [id3]]，
    即"列表套列表"（构造函数里的 assert 也在检查这一点）；
    prompt_length —— prompt 的 token 长度，用于把 prompt 部分截掉。
    为什么保留：与 KeywordsStoppingCriteria 相比，id 匹配更快但更容易漏判
    （同一文字的切分方式可能不同）；generate_completions 里有被注释掉的调用。
    """
    def __init__(self, stop_id_sequences, prompt_length):
        assert isinstance(stop_id_sequences[0], list), "stop_id_sequences should be a list of list of ids"
        self.stop_sequences = stop_id_sequences
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        sequences_should_be_stopped = []
        for i in range(input_ids.shape[0]):
            # 截掉前 prompt_length 个 token，只保留"新生成"的 token id 列表。
            ids = input_ids[i][self.prompt_length:].tolist()
            should_be_stopped = False
            for stop_sequence in self.stop_sequences:
                if input_ids.shape[0] == 1:
                    # 批里只有一条序列时走快速路径：只需看最后 len(stop_sequence) 个 id
                    # （生成是从左往右追加的，停止序列只可能出现在末尾）。
                    _ids = ids[-len(stop_sequence):]
                else:
                    _ids = ids
                # 从后往前、以停止序列长度为步长滑窗，逐段比对是否等于停止序列。
                for j in range(len(_ids), 0, -len(stop_sequence)):
                    if _ids[max(j - len(stop_sequence), 0): j] == stop_sequence:
                        should_be_stopped = True
                        break
                if should_be_stopped:
                    break
            sequences_should_be_stopped.append(should_be_stopped)
        # 同样是"批内全部该停"才返回 True（见 KeywordsStoppingCriteria 的说明）。
        return all(sequences_should_be_stopped)


class KeyWordsCriteria(StoppingCriteria):
    """按"token id 序列"判断停止的准则之一（最简版，当前未启用，仅作备选）。

    做什么：每生成一步，只看每条序列"末尾"的若干 token id 是否恰好等于某个
    停止序列；等于则该序列应停止。
    输入：stop_id_sequences —— 形如 [[id1, id2], [id3]] 的"列表套列表"。
    与 KeyWordsCriteriaTrunc 的区别：本类不记录 prompt 长度，直接在整个
    input_ids（含 prompt）的末尾上做比较；实现更简单，但停止词若出现在
    中间（其后又继续生成了）则检测不到。generate_completions 里有被注释掉的调用。
    """
    def __init__(self, stop_id_sequences):
        assert isinstance(stop_id_sequences[0], list), "stop_id_sequences should be a list of list of ids"
        self.stop_sequences = stop_id_sequences

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        sequences_should_be_stopped = []
        for i in range(input_ids.shape[0]):
            sequence_should_be_stopped = False
            for stop_sequence in self.stop_sequences:
                # 只看每条序列"最末尾"的 len(stop_sequence) 个 token 是否恰好
                # 等于某个停止序列（逐 id 精确比对）。
                if input_ids[i][-len(stop_sequence):].tolist() == stop_sequence:
                    sequence_should_be_stopped = True
                    break
            sequences_should_be_stopped.append(sequence_should_be_stopped)
        # 批内全部序列都该停时，才让整批生成停下来。
        return all(sequences_should_be_stopped)


# ----------------------------------------------------------------------------
# 批量续写主函数：评测脚本拿到 prompt 列表后，就是靠它让模型逐批生成答案。
# ----------------------------------------------------------------------------
@torch.no_grad()
def generate_completions(model, tokenizer, prompts, batch_size=1, stop_id_sequences=None, add_special_tokens=True, disable_tqdm=False, **generation_kwargs):
    """对一批 prompt 做批量续写，返回"只含新生成文字"的字符串列表。

    （上一行的 @torch.no_grad() 是装饰器：关闭梯度计算。推理不需要反向传播，
    关掉它可以省显存、提速度。）

    输入：
      model / tokenizer：已加载好的 HuggingFace 模型与分词器；
      prompts：字符串列表，每条是一个完整的提示词（例如一道数学题的题面）；
      batch_size：每批同时送入 GPU 的条数（越大越快，但越吃显存）；
      stop_id_sequences：停止关键词"字符串"列表（如 ["---", 三连换行]）。
        注意：默认值虽是 None，但函数内部没有对 None 做保护——真传 None 会在
        停止准则的 for 循环和后面的 split 处抛 TypeError，调用方必须传列表；
      add_special_tokens：分词时是否自动添加模型要求的特殊符号（如句首 <s>）；
      disable_tqdm：是否关闭 tqdm 进度条；
      **generation_kwargs：其余参数原样透传给 model.generate()，常见的有
        max_new_tokens（最多新生成多少 token）、do_sample（是否随机采样）、
        temperature（采样温度，越高越随机）、num_return_sequences（每条 prompt
        生成几条候选答案）。
    输出：字符串列表，长度 = len(prompts) * num_return_sequences；每个元素是
      "去掉 prompt 前缀、去掉停止词之后"的模型续写文本。
    为什么需要它：评测要一次性跑成百上千道题，逐条手动 tokenize、生成、剥
    prompt 太繁琐且低效；本函数把这些步骤打包成"进 prompt 列表、出答案列表"。
    """
    generations = []
    if not disable_tqdm:
        # tqdm 进度条：在终端显示"已完成多少条"，纯粹为了观察进度，不影响结果。
        progress = tqdm.tqdm(total=len(prompts), desc="Generating Completions")

    # 每条 prompt 要生成几条答案（默认 1 条），从透传参数里取出来备用。
    num_return_sequences = generation_kwargs.get("num_return_sequences", 1)
    # 按 batch_size 把 prompts 切片，逐批处理。
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i+batch_size]
        # tokenize：把文字转成 token id。padding="longest" 表示把批内较短的
        # 句子补齐到本批最长那条的长度（批处理要求矩阵各行等长）；
        # return_tensors="pt" 表示返回 PyTorch 张量而不是普通列表。
        tokenized_prompts = tokenizer(batch_prompts, padding="longest", return_tensors="pt", add_special_tokens=add_special_tokens)
        batch_input_ids = tokenized_prompts.input_ids
        # attention_mask：0/1 掩码，标记哪些位置是真实 token(1)、哪些是补齐用的 padding(0)，
        # 让模型计算注意力时忽略 padding。
        attention_mask = tokenized_prompts.attention_mask

        # 如果模型在 GPU（cuda）上，输入张量也要搬到 GPU，否则设备不匹配会报错。
        if model.device.type == "cuda":
            batch_input_ids = batch_input_ids.cuda()
            attention_mask = attention_mask.cuda()

        # try:
        # 构造"按关键词停止"的准则；注意这里传入的是字符串列表。
        # （若 stop_id_sequences 为 None，准则内部 for word in None 会抛 TypeError。）
        stop_criteria = KeywordsStoppingCriteria(stop_id_sequences, tokenizer)
        # model.generate：HuggingFace 的标准文本生成接口，自回归地一个 token
        # 一个 token 往外续写，直到批内全部序列触发停止准则、或达到 max_new_tokens。
        # 返回的 batch_outputs 是 token id 矩阵，且"包含 prompt 部分"
        # （prompt id 与新生成 id 拼在一起），后面需要把 prompt 剥掉。
        batch_outputs = model.generate(
            input_ids=batch_input_ids,
            attention_mask=attention_mask,
            stopping_criteria=StoppingCriteriaList([stop_criteria]),
            # stopping_criteria=[KeyWordsCriteria(stop_id_sequences)] if stop_id_sequences else None,
            # stopping_criteria=[KeyWordsCriteriaTrunc(stop_id_sequences, batch_input_ids.size(1))] if stop_id_sequences else None,
            **generation_kwargs
        )

        # the stopping criteria is applied at batch level, so if other examples are not stopped, the entire batch will continue to generate.
        # so some outputs still have the stop sequence, which we need to remove.
        # （下方被注释掉的代码是旧方案：在 token id 层面把停止词之后的内容替换成
        #   pad；现已被后文"解码成文字后用 split 切掉停止词"的做法取代。）
        # if stop_id_sequences:
        #     for output_idx in range(batch_outputs.shape[0]):
        #         for token_idx in range(batch_input_ids.shape[1], batch_outputs.shape[1]):
        #             if any(batch_outputs[output_idx, token_idx: token_idx+len(stop_sequence)].tolist() == stop_sequence for stop_sequence in stop_id_sequences):
        #                 batch_outputs[output_idx, token_idx:] = tokenizer.pad_token_id
        #                 break
        
        # remove the prompt from the output
        # we need to re-encode the prompt because we need to make sure the special tokens are treated the same way as in the outputs.
        # we changed our previous way of truncating the output token ids dicrectly because some tokenizer (e.g., llama) won't add space token before the first token.
        # space is important for some tasks (e.g., code completion).
        # 上面英文注释的意思：generate 的结果里混着 prompt，需要去掉。做法是
        # "把输出和 prompt 都解码成文字，再按字符长度切掉前缀"，而不是直接按
        # token 个数硬切——因为某些分词器（如 llama）在第一个 token 前不加空格，
        # 按 token 位置切会把空格切丢，影响代码补全这类对空格敏感的任务。
        # batch_decode：把 id 矩阵逐行解码回文字；skip_special_tokens=True 表示
        # 丢弃 <s>、<pad> 等特殊符号，只保留可读文本。
        batch_outputs = tokenizer.batch_decode(batch_outputs, skip_special_tokens=True)
        batch_prompts = tokenizer.batch_decode(batch_input_ids, skip_special_tokens=True)
        # duplicate the prompts to match the number of return sequences
        # 若每条 prompt 生成 num_return_sequences 条答案，输出行数会是 prompt 数的
        # 整数倍；把每条 prompt 文本复制相应份数，才能与输出一一对应（供 zip 配对）。
        batch_prompts = [prompt for prompt in batch_prompts for _ in range(num_return_sequences)]
        # 核心一步：output[len(prompt):] 按"字符数"切掉开头的 prompt 前缀，
        # 剩下的就是模型真正新生成的文字。
        batch_generations = [
            output[len(prompt):] for prompt, output in zip(batch_prompts, batch_outputs)
        ]

        # remove the remain stop sequence from the output.
        # 由于停止准则是"整批"生效的（见 KeywordsStoppingCriteria），先停的序列
        # 输出里可能仍残留停止词；这里用字符串 split 把停止词及其后的内容切掉。
        # 疑似问题（只报告不修改）：内层循环每次都拿"切分前的旧值 prediction"
        # 去 split，而结果写回 batch_generations[idx]——配多个停止词时，后一次
        # 切分会覆盖前一次的清理结果，只有列表中最后一个停止词真正生效。
        for idx, prediction in enumerate(batch_generations):
            for stop_sequence in stop_id_sequences:
                batch_generations[idx] = prediction.split(stop_sequence)[0]

        # 本批结果并入总列表。
        generations += batch_generations

        if not disable_tqdm:
            # 更新进度条。疑似问题（只报告不修改）：此处 batch_prompts 已被上面
            # 重新赋值为"解码后的 prompt"列表（长度=批大小，未乘
            # num_return_sequences），再除以 num_return_sequences 会让进度条
            # 在 num_return_sequences>1 时走得偏慢，只影响显示不影响结果。
            progress.update(len(batch_prompts)//num_return_sequences)

    # 收尾校验：生成总条数必须等于 prompt 数 * 每条生成数，防止中途丢样本。
    assert len(generations) == len(prompts) * num_return_sequences, "number of generations should be equal to number of prompts * num_return_sequences"
    return generations


# ----------------------------------------------------------------------------
# 模型加载入口：评测脚本使用"HuggingFace 后端"时，第一步就是调它拿到
# (model, tokenizer) 二元组，再交给 generate_completions 做批量生成。
# ----------------------------------------------------------------------------
def load_hf_lm_and_tokenizer(
        model_name_or_path, 
        tokenizer_name_or_path=None, 
        device_map="auto", 
        load_in_8bit=False, 
        load_in_half=True,
        gptq_model=False,
        use_fast_tokenizer=False,
        padding_side="left",
        use_safetensors=False,
    ):
    """加载 HuggingFace 因果语言模型和配套分词器，返回 (model, tokenizer)。

    名词解释：
      因果语言模型（CausalLM）：只会"从左往右"续写的 GPT 类模型；
      tokenizer：文字 <-> token id 的转换器，必须与模型配套；
      device_map：由 accelerate 库实现的"模型摆放方案"。默认 "auto" 表示自动
        把模型各层分配到可用的多块 GPU 上（单卡放不下时甚至借用 CPU 内存）；
      load_in_half / fp16（半精度）：每个数用 16 位浮点存储，显存占用减半、
        速度更快，精度损失对评测通常可忽略；
      load_in_8bit（8bit 量化）：用 bitsandbytes 库把权重压到 8 位整数，进一步省显存；
      gptq_model：GPTQ 是另一种（离线）量化格式，需要专门的 auto_gptq 库加载；
      use_safetensors：是否强制用 safetensors 格式（比传统 pickle .bin 更安全、
        加载更快的权重文件格式）；
      padding_side="left"：批量生成时把补齐符（pad token）放在句子左边，这样
        所有序列的"真实结尾"都对齐在最右侧，续写才不会错误地接在 padding 之后
        ——这是"左填充"，与训练时常用的右填充相反，对 generate 很重要。
    输入：model_name_or_path 为模型名（Hub id）或本地 checkpoint 目录，其余参数
      见上方签名与默认值；tokenizer_name_or_path 可单独指定分词器路径。
    输出：(model, tokenizer)；model 已切换到 eval()（推理）模式。
    """
    import torch 
    # （说明：torch/transformers 在函数内部才 import，属于"惰性导入"——
    #   让不使用本函数的进程不必付出加载这些重型库的开销。）
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 没单独指定 tokenizer 路径时，默认 tokenizer 与模型放在同一个 checkpoint 里。
    if not tokenizer_name_or_path:
        tokenizer_name_or_path = model_name_or_path
    # trust_remote_code=True：允许执行模型仓库自带的自定义建模代码（一些新架构
    # 必须开启才能加载）；use_fast：是否使用 Rust 实现的快速分词器。
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, use_fast=use_fast_tokenizer, padding_side=padding_side, trust_remote_code=True)
    # tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, legacy=False, use_fast=use_fast_tokenizer, padding_side=padding_side, trust_remote_code=True)

    # set pad token to eos token if pad token is not set
    # pad token（补齐符）：批量推理时用来把短句子补到等长的特殊符号。
    # 有些模型（如 llama 系）出厂就没定义 pad token，这里做兜底：
    # 优先借用 unk token（未知词符号），其次借用 eos token（句子结束符），
    # 两者都没有就直接报错。（注意：上方原有英文注释只提到 eos，实际代码先试 unk。）
    if tokenizer.pad_token is None:
        if tokenizer.unk_token:
            tokenizer.pad_token = tokenizer.unk_token
            tokenizer.pad_token_id = tokenizer.unk_token_id
        elif tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            raise ValueError("You are using a new tokenizer without a pad token."
                            "This is not supported by this script.")

    # （下面几行是被注释掉的旧版兜底逻辑"只借用 unk"，已被上方"先 unk 后 eos
    #   再报错"的新逻辑取代，保留仅作历史参考。）
    # if tokenizer.pad_token is None:
    #     tokenizer.pad_token = tokenizer.unk_token
    #     tokenizer.pad_token_id = tokenizer.unk_token_id

    # 三种加载方式按优先级分支：GPTQ 量化 > 8bit 量化 > 普通 fp16。
    if gptq_model:
        # GPTQ 量化模型：用 auto_gptq 库加载（权重已被离线压缩到约 4bit）；
        # use_triton=True 表示用 OpenAI Triton 内核加速反量化计算；
        # 固定放在 "cuda:0"，即第一块 GPU。
        from auto_gptq import AutoGPTQForCausalLM
        model_wrapper = AutoGPTQForCausalLM.from_quantized(
            model_name_or_path, device="cuda:0", use_triton=True
        )
        # 取出包装器里面的真实 nn.Module，方便后续与普通模型统一调用。
        model = model_wrapper.model
    elif load_in_8bit:
        # 8bit 量化加载：由 bitsandbytes 在加载时即时量化，显存占用约为 fp16 的一半。
        # 注意：这一分支没有传 trust_remote_code / torch_dtype 等参数（与默认分支不同）。
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, 
            device_map=device_map, 
            load_in_8bit=True
        )
    else:
        # return "", tokenizer
        # defaul load in float16
        # 默认分支：以 fp16（半精度）加载普通 HuggingFace 模型。
        # device_map 决定模型放到哪些设备：默认 "auto" 时由 accelerate 自动
        # 在多块 GPU 之间切分模型层（大模型单卡放不下时特别有用）。
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path,
                                                     torch_dtype=torch.float16,
                                                     device_map=device_map,
                                                     trust_remote_code=True,
                                                     use_safetensors=use_safetensors)
        # 有 GPU 就把模型搬上 GPU。疑似冗余（只报告不修改）：device_map="auto"
        # 已把模型分散放置到多卡时，再整体 .cuda() 可能引发冲突或告警。
        if torch.cuda.is_available():
            model = model.cuda()
        # load_in_half=True 时确保权重为 fp16；.half() 即"转成半精度"。
        if load_in_half:
            model = model.half()
    # eval()：切换到推理模式（关闭 dropout 等只在训练时生效的行为）。
    model.eval()
    return model, tokenizer


def _test_generate_completions():
    """本文件的"手动冒烟测试"：直接 `python model_utils.py` 时运行。

    做什么：加载本地的 codellama_7b checkpoint，用两条"找规律续写加法"的小
    prompt 调 generate_completions，打印生成结果，人工确认加载、生成与停止
    逻辑是否正常。
    注意：模型路径 "../models/codellama_7b/v1-16k" 是写死的相对路径，机器上
    没有这个目录就会失败；评测主流程不会调用本函数。
    """
    model_name_or_path = "../models/codellama_7b/v1-16k"
    # 加载本地 codellama checkpoint：fp16 半精度、快速分词器、safetensors 权重格式。
    llm, tokenizer = load_hf_lm_and_tokenizer(
                        model_name_or_path=model_name_or_path, 
                        load_in_half=True,
                        use_fast_tokenizer=True,
                        use_safetensors=True,
                    )
    # some math word problems
    # 两条"找规律填空"式 prompt：模型应续写出等号右边的数字。
    # （原有英文注释说是 math word problems，实际是简单的加法模式续写。）
    prompts = [
        "---\n1+1=2\n---2+2=4\n---3+3=6\n---4+4=8\n---5+5=10\n---6+6=",
        "---\n1+1=2\n---12+12=24\n---3+3=6\n---12345+12345=",
        # "A train leaves Chicago at 7am and travels at 60mph. Another train leaves Chicago at 9am and travels at 80mph. When will the second train overtake the first?",
        # "The sum of two numbers is 10. The difference of the same two numbers is 4. What are the two numbers?",
    ]

    # 停止关键词：连续三个换行或 "---" 分隔线一出现就停止续写。
    # 注意：传给 generate_completions 的参数名叫 stop_id_sequences，但实际
    # 内容是"字符串"（与 KeywordsStoppingCriteria 按文字匹配的用法一致）。
    stop_sequences = ["\n\n\n", "---"]
    # Because many tokenizers will treat the word after space differently from the original word alone, 
    # to be consistent, we add a space before tokenization and remove it after tokenization.
    # stop_id_sequences = [tokenizer.encode(" " + x, add_special_tokens=False)[1:] for x in stop_sequences]
    # 调用批量生成：每条最多新增 128 个 token，每批 16 条 prompt。
    # （被注释掉的 stop_id_sequences=stop_id_sequences 是"按 token id 停止"的
    #   旧写法；现行代码直接把字符串列表传进去，按文字匹配停止。）
    outputs = generate_completions(
            model=llm,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=128,
            batch_size=16,
            # stop_id_sequences=stop_id_sequences,
            stop_id_sequences=stop_sequences,
    )
    print(outputs)

# 只有把本文件当脚本直接运行（python model_utils.py）时才执行测试；
# 被其他模块 import 时不会运行。
if __name__ == "__main__":
    _test_generate_completions()