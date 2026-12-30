"""LoRA adapter 权重合并小工具（命令行脚本）。

【背景名词】
  LoRA（Low-Rank Adaptation）：一种省资源的微调方法——冻结大模型原有权重，
    只训练旁挂的一对小矩阵（称为 adapter，适配器）。训练产物 checkpoint
    （检查点，即保存到磁盘的权重文件）只有几十 MB，但推理时需要
    "基座模型 + adapter"两部分一起加载。
  PEFT：HuggingFace 管理 LoRA 等"参数高效微调"方法的库。
  合并（merge）：把 adapter 的增量权重加回基座模型，得到一个与普通模型
    完全等价的单一 checkpoint——之后评测/部署不再依赖 PEFT，加载更快更通用。
    AgentPO 训练出的"协作者"LoRA 权重，评测前就可用本脚本合并。

【本脚本做什么】
  1) 用 AutoPeftModelForCausalLM 加载"基座 + LoRA adapter"；
  2) merge_and_unload() 把 adapter 权重融进基座并卸掉 LoRA 结构；
  3) 以 fp16（半精度）+ safetensors 格式、按 3GB 分片保存到输出目录；
  4) 一并保存 tokenizer（分词器，文字与 token id 的转换器）；
  5) 可选：--push_to_hub 时改为先存临时目录，再上传到 HuggingFace Hub 仓库。

【怎么用】（脚本下方原有的英文示例注释给了同样的例子）
  python merge_adapter_weights.py --peft_model_id <adapter目录或Hub模型id>
      --output_dir merged-weights --save_tokenizer True
"""
from dataclasses import dataclass, field
# tempfile：创建/管理临时目录（push_to_hub 模式用）；Optional：类型标注"可为 None"。
import tempfile
from typing import Optional
import torch
# AutoPeftModelForCausalLM：PEFT 库的自动加载器——识别目录里的 adapter_config.json
# （记录了基座模型是谁、LoRA 秩多大等），自动先加载基座模型再挂上 LoRA adapter。
from peft import AutoPeftModelForCausalLM
# AutoTokenizer：分词器加载器；HfArgumentParser：把一个 dataclass 的字段自动
# 翻译成命令行参数（根据字段名/类型/默认值/metadata 生成 --xxx 参数与帮助文本）。
from transformers import AutoTokenizer, HfArgumentParser
# HfApi：HuggingFace Hub 的客户端接口（上传模型仓库等）。
from huggingface_hub import HfApi

# 下面两行是原有的用法示例注释。注意示例写的路径是 scripts/merge_adapter_weights.py，
# 而本文件实际位于 evaluation/ 目录（示例路径与实际位置不符，只报告不修改）；
# 各参数的含义详见下方 ScriptArguments 的 docstring。
# Example usage:
# python scripts/merge_adapter_weights.py --peft_model_id falcon-180b-lora-fa --output_dir merged-weights --save_tokenizer True

def save_model(model_path_or_id, save_dir, save_tokenizer=True):
  """加载"基座模型 + LoRA adapter"，合并权重后把完整模型与 tokenizer 存到 save_dir。

  输入：
    model_path_or_id：PEFT checkpoint 的本地目录或 HuggingFace Hub 模型 id，
      目录里需有 adapter_config.json 和 adapter 权重文件；
    save_dir：合并后完整模型的保存目录；
    save_tokenizer：名义上是"是否保存 tokenizer"，实际控制的是"tokenizer 从
      哪里加载"——两个分支最终都会保存 tokenizer（疑似逻辑问题，只报告不修改，
      详见下方注释）。
  输出：无返回值；产物直接写入 save_dir（safetensors 格式、单片最大 3GB）。
  """
  # low_cpu_mem_usage=True：先搭一个"空壳"模型骨架再灌权重，避免加载瞬间在
  # CPU 内存里同时存在两份模型（对超大模型是救命的）；
  # torch_dtype=torch.float16：以半精度加载，内存/显存占用减半。
  model = AutoPeftModelForCausalLM.from_pretrained(
      model_path_or_id,
      low_cpu_mem_usage=True,
      torch_dtype=torch.float16,
  )  
  # Merge LoRA and base model and save
  # merge_and_unload()：执行"合并"。LoRA 的原理是给原权重矩阵 W 挂一对小矩阵
  # B、A 做旁路（输出 = Wx + BAx），合并即计算 W' = W + BA 写回原权重，然后
  # 拆掉旁路结构，得到一个与"全量微调"产物等价的普通模型。好处：之后评测/部署
  # 不再需要安装 PEFT，也没有旁路带来的额外推理开销。
  model = model.merge_and_unload()        
  # 保存合并后的完整模型：safe_serialization=True 表示存成 safetensors 格式
  # （相比传统 pickle .bin 更安全、加载更快）；max_shard_size="3GB" 表示权重
  # 文件超过 3GB 就自动切分成多片，便于传输与断点续传。
  model.save_pretrained(save_dir, safe_serialization=True, max_shard_size="3GB")
  
  # save tokenizer
  # tokenizer（分词器）必须和模型一起保存，否则下游加载 merged 目录时只有权重、
  # 没有"文字 <-> token id"的转换规则，无法直接使用。
  # 疑似逻辑问题（只报告不修改）：这个 if/else 决定的其实是"tokenizer 从哪里加载"，
  # 而且无论走哪个分支，函数末尾都会执行 tokenizer.save_pretrained 把它存下来——
  # 即 save_tokenizer=False 并不能阻止保存 tokenizer，只是改成从基座模型目录加载。
  # （LoRA checkpoint 目录里经常根本没有 tokenizer 文件，此时 True 分支反而可能
  #   加载失败；上游 TRL 原版脚本里，这个 if 是把"加载 + 保存"两步一起包住的。）
  if save_tokenizer:
    # True 分支：假设 PEFT checkpoint 目录里自带 tokenizer 文件，直接从那里加载。
    tokenizer = AutoTokenizer.from_pretrained(model_path_or_id)
  else:
    # False 分支：从 adapter_config.json 记录的"基座模型"路径/Hub id 加载 tokenizer。
    # peft_config["default"] 是名为 "default" 的那套 adapter 配置（PEFT 的默认命名）。
    base_model_path=model.peft_config["default"].base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)

  # 无论上面走哪个分支都会执行这一行：把 tokenizer 的词表、特殊符号配置等文件
  # 一并存进 save_dir，让合并后的目录"开箱即用"。
  tokenizer.save_pretrained(save_dir) 


# ----------------------------------------------------------------------------
# 命令行参数定义 + 脚本主流程。注意：本文件不定义 main() 函数，下面这些都是
# "模块级代码"——只要运行本脚本就会直接执行（也因此本文件不适合被 import）。
# ----------------------------------------------------------------------------
@dataclass
class ScriptArguments:
    """命令行参数定义表（dataclass：自动生成构造函数的"数据类"）。

    HfArgumentParser 会读取每个字段的"字段名/类型/默认值/metadata.help"，
    自动生成同名命令行参数：如字段 peft_model_id 对应 --peft_model_id，
    metadata 里的 help 文本会成为 --help 输出中的参数说明。
    各字段含义：
      peft_model_id：必填，PEFT(LoRA) checkpoint 的目录或 Hub 模型 id；
      output_dir：合并结果的保存目录，默认 "merged-weights"；
      save_tokenizer：控制 tokenizer 的加载来源（见 save_model 里的说明），默认 True；
      push_to_hub：是否把合并结果上传到 HuggingFace Hub，默认 False；
      repository_id：上传用的仓库名；不给就取 peft_model_id 路径的最后一段。
    """
    peft_model_id: str = field(metadata={"help": "model id or path to model"})
    output_dir: Optional[str] = field(default="merged-weights", metadata={"help": "where the merged model should be saved"})
    save_tokenizer: Optional[bool] = field(default=True, metadata={"help": "whether to save the tokenizer"})
    push_to_hub: Optional[bool] = field(default=False, metadata={"help": "whether to push the model to the hub"})
    repository_id: Optional[str] = field(default=None, metadata={"help": "the model name"})

# HfArgumentParser：按 ScriptArguments 的定义解析命令行，
# parse_args_into_dataclasses() 返回 dataclass 实例列表（这里只有一个），取 [0]。
parser = HfArgumentParser(ScriptArguments)
args = parser.parse_args_into_dataclasses()[0]
# HfApi：HuggingFace Hub 客户端，用于上传模型仓库。
api = HfApi()

# 两种运行模式：
# 1) push_to_hub=True：先合并到一个临时目录（with 块结束自动删除），再整体上传。
if args.push_to_hub:
  # 仓库名优先用 --repository_id；没给就取 peft_model_id 按 "/" 切分的最后一段
  # （如 "org/falcon-lora" -> "falcon-lora"）。
  repo_id = args.repository_id if args.repository_id else args.peft_model_id.split('/')[-1]
  # TemporaryDirectory：创建临时目录并在退出 with 时自动清理，避免占满磁盘。
  with tempfile.TemporaryDirectory() as temp_dir:
    save_model(args.peft_model_id, temp_dir, args.save_tokenizer)
    # upload_large_folder：面向大文件夹的分块上传接口（支持断点续传）；
    # repo_type="model" 表示上传的是模型仓库（Hub 上还有 dataset/space 类型）。
    api.upload_large_folder(
      folder_path=temp_dir,
      repo_id=repo_id,
      repo_type="model",
    )
else:
  # 2) 默认模式：合并结果直接保存到本地 --output_dir（默认 merged-weights 目录）。
  save_model(args.peft_model_id, args.output_dir, args.save_tokenizer)