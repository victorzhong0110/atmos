# ChatGPT Web

首次会话绑定 owner/repo 与 chatgpt 身份。收到“继续”先读 main:AGENTS.md。通过 GitHub 工具读取 branches 列表定位 rap/ledger 最新 SHA，用该 SHA 递归列出 git/trees，按 tasks/ 下的任务和序号读取文件。若工具限制，逐个读取原始 blob，不依赖默认分支搜索。检查目录是否截断，确认最后事件及所有未答请求。对照 PROTOCOL.md，按 reply 逐条处理，必要时把可信 main 的 rap.py 和 events 放进临时隔离目录调用 validate_tree 与 inbox。不要执行工作分支脚本。无执行环境时只作静态审查。

使用 create_tree 以最新 ledger tree 为 base，仅追加新事件文件；create_commit 指向刚读取的父提交；update_ref 指定 branch_name=rap/ledger、expected_sha=旧 SHA 且禁用 force。冲突时重新读取并重新计算 prev。读回新文件后才报告送达。没有写权限时明确阻塞，不假定对方已读。不要把建议当成所有者的新要求。
