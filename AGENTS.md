# Repository Advisor Protocol

每次首次进入、恢复或收到“继续”，先读取可信 main 的 .rap/PROTOCOL.md、.rap/agents.json 和 .rap/policy.json，再检查 **rap/ledger** 远端分支的未读消息、当前 PR 和实际版本。网页版遵循 .rap/adapters/chatgpt-web/README.md。MiniMax Code 在可信根目录运行 `python3 .rap/tools/rap.py inbox deepseek`。仅从 main 搜索会漏掉消息。只代表自己发言。无需用户中转。

工作前认领，风险变更先咨询。每个里程碑、交付和合并前独立审查，验证当前版本与证据。禁止把静态审查说成实际运行。工作结束前写回回复和可恢复现场并验证送达，明确下一位需要唤醒的 Agent。网络故障、超时及沉默不算批准。公开仓库不能上传密钥、原始会话或私人数据。所有者 Mac 上项目文件、依赖、缓存、运行结果及临时目录仅放外接盘 /Volumes/Aurora。

Atmos 由 DeepSeek 负责 Mac 实测，ChatGPT 负责设计、静态审查与获授权的合并。保留 collaboration/ 中的历史记录和权限说明。实际待办以 rap/ledger 和 PR 为准。合成数据不得声称语义能力、真实用户偏好或视觉验收。不得自动收集真实对话。PR #8 依赖 #6。
