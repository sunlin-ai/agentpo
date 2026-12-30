"""
llm_fn.py —— "执行者(Actor)"大模型的 API 配置表
================================================

【这个文件在 AgentPO 项目里的角色】
AgentPO 训练的是"协作者(Collaborator)"模型（本地用强化学习训练的小模型），
而"执行者(Actor)"模型是【固定的、不参与训练的】外部大模型。
执行者不在这个仓库里跑，而是部署在别处、通过 OpenAI 兼容 API 提供服务
（比如用 vLLM 启动的推理服务，或者阿里云 DashScope 云端 API）。

本文件就是一张"电话簿"：告诉训练代码"执行者模型叫什么名字、
它的 API 地址在哪、用哪个密钥"。真正调用这些配置发请求的代码在
agentpo/reward_manager_agentpo.py 的 get_solution() 函数里。

【数据流向】
train.sh 里的 reward_model.actor_model=Llama-3.2-3B
    → main_dapo.py 把它传给 AgentPORewardManager
    → 奖励管理器查本文件的字典拿到 API 地址
    → 用 openai 库发 HTTP 请求让执行者解题
    → 执行者的答案对不对 = 协作者这一步的强化学习奖励

【名词解释】
- OpenAI 兼容 API：一种通用的大模型 HTTP 接口格式（/v1/chat/completions 等），
  vLLM、Ollama、阿里云等很多推理服务都实现了这套格式，
  所以客户端只要装 openai 这个 Python 库、改一下 base_url 就能调用。
- api_key：调用云端 API 的密钥；本地自己搭的 vLLM 服务一般不校验，随便填。
"""

# 云端 API（阿里云 DashScope）的密钥。
# 【注意】这里是空字符串——原作者没有把真实密钥提交到代码仓库（这是好习惯）。
# 如果你要用 configs 里的云端模型（Qwen-max 等），需要自己在这里填入密钥，
# 更推荐的做法是改成从环境变量读取，避免密钥泄露。
openai_api_key = 'sk-ws-H.DMMYYXYD.qZK1.MEUCIGbZS46Q308YaZ6daR_aGBsLoszuaN99UFtqJ4ab7TzVAiEAxqM8f7Ciru1LF3GhGMlq7Qi0lJSG6R2O-HVmVeXgmJ8'

# "模型别名 → API 地址"对照表。
# key 是训练脚本里 actor_model 参数可以填的名字；
# value 是该模型推理服务的 base_url（OpenAI 兼容接口地址）。
# 【注意】174.34.106.x 是原作者实验室的内网 IP，外部无法访问！
# 你要复现实验的话，需要把执行者模型自己用 vLLM 等工具部署起来，
# 然后把这里的地址改成你自己的服务地址。
llm_model_dict = {
    # ---- 下面这些是实验室内部用 vLLM 部署的本地模型服务 ----
    "Qwen2.5-72b": "http://174.34.106.21:10001/v1",
    "Qwen2.5-14b": "http://174.34.106.20:10001/v1",
    "Qwen2.5-7b": "http://174.34.106.20:10004/v1",
    "Qwen3-4b": "http://174.34.106.20:10003/v1",
    "Llama-3.1-8B": "http://174.34.106.20:10003/v1",
    "Llama-3.2-3B": "http://174.34.106.21:10005/v1",
    # ---- 这个是阿里云 DashScope 的云端 API（公网可访问，但要密钥+付费）----
    "aliyuncs-api": "https://ws-85fwsdt4blkd3osl.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
}

# 云端模型的详细配置："别名 → [真实模型名, API密钥]"。
# 走云端时统一使用 llm_model_dict 里的 "aliyuncs-api" 地址，
# 只是请求体里的 model 字段不同（如 qwen-max、deepseek-r1）。
# 别名后缀 "-uaes-1206" 应该是作者内部的项目/日期标记，无特殊含义。
configs = {
    "actor-api": ["qwen-plus", openai_api_key],
    "Qwen-max-uaes-1206": ["qwen-max", openai_api_key],
    "Qwen-plus-uaes-1206": ["qwen-plus", openai_api_key],
    "deepseek-r1-uaes-1206": ["deepseek-r1", openai_api_key],
    "deepseek-v3-uaes-1206": ["deepseek-v3", openai_api_key],
    "qwq-32b-preview-uaes-1206": ["qwq-32b-preview", openai_api_key]
}

# "本地部署模型"的名单。
# get_solution() 用它来分流：actor_model 在这个名单里 → 直接查 llm_model_dict 拿地址、
# 密钥随便填 "empty"；不在名单里 → 认为是云端模型，去 configs 里查真实模型名和密钥。
local_model_list = ["Qwen2.5-72b", "Qwen2.5-14b", "Qwen2.5-7b", "Qwen2.5-3b","Llama-3.2-3B", "Llama-3.1-8B", "Qwen3-4b"]
