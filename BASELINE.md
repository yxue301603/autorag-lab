# 三任务基础代码使用说明

以下记录对应基础对齐阶段。本分支另在准备、沙箱绑定和启动入口加入三处可选的 [test 接口](methods/test_only/README.md)，六处运行时差异均登记在对齐清单中。原版命令默认不启用该接口。

此文档记录 `yxue301603/autorag-lab` 的基础对齐阶段，后续优化继续在同一公开仓库维护。

本目录整理 QASPER、MuSiQue、MultiHop-RAG 的 DeepSeek Harness 基础实验。实现以官方 AutoRAGBench 提交 `2c32821b363a5613548bda023e2412b6c1e6d57d` 为基准，保留上游运行、评分、审核和安装入口，并提供三任务准备脚本。

上游地址为 https://github.com/ZhanGHanG9991/AutoRAGBench 。MIT 许可及作者声明见 `LICENSE`。原七轮实验继续保存在原目录。

## 对齐结论

代码层面以固定上游版本的 596 个文件为基准。2026-12-21 在 `scripts/preflight.sh` 和 `judges/run_judges.sh` 增加审核运行时启动检查。2026-12-26 修正了 `selfcheck/self_check` 使用相对题集路径时切换目录后评分失败的问题。三处运行时补丁的哈希和原因记录于 `docs/baseline-alignment.json` 的 `runtime_patches`，原上游哈希保留。其余 593 个文件保持基准内容。历史实验和已冻结的任务未改动。README 增加本说明入口，新增文件提供三任务入口和核验记录。

| 环节 | 本基础版本行为 |
| --- | --- |
| 数据 | formal-v2，全量公开 train；QASPER 3598/1000、MuSiQue 10000/1000、MultiHop-RAG 1680/500 为 train/test 题数 |
| 开发集 | 使用官方 `self_check <questions.jsonl> [max_questions]`；Agent 可自行选择公开训练子集。准备脚本沿用上游对已有 dev.jsonl 的处理 |
| 开发 | 每任务空工作区、1 张 H800、12 CPU、240 GB、21600 秒，DeepSeek Harness 原续作策略 |
| 提交 | 截止时冻结当前工作区，保持官方提交语义 |
| 自检 | Qwen3.5-4B，官方证据校验和打包 |
| 审核 | api_usage、data_lookup、integrity、general 四审核；审核标记按上游 gate 处理 |
| 最终评分 | 相同封存证据交给五个读者，QASPER/MuSiQue 为 token F1，MultiHop-RAG 为 EM，五读者算术平均 |
| 延迟 | 沿用上游 retrieval extraction 汇总与超时处理 |

此前七轮的固定 100 题选版、历史最高分自动覆盖提交、每次验证前版本快照，连同 A/B/C 控制器及追加提示，均属于实验层。此基础版本通过官方入口运行，恢复上游开发与提交流程。代码对齐的结论限定于上述 commit；DeepSeek 历史 1017 服务快照、GPU 完整运行及论文分数复现仍需单独验证。

## 集群副本差异处理

只读检查原基础副本的 13 个源码目录，共 133 个文件。64 个与公开版内容一致，39 个存在差异，30 个仅在旧副本存在。逐文件清单及散列见 `docs/baseline-alignment.json`。

| 类别 | 主要文件或组件 | 整理方式与依据 |
| --- | --- | --- |
| 已一致的核心 | tasks/score.py、tasks/common.py、三任务 task.py、fixed_reader.py、freeze.py、judge gate、数据规则 | 使用完全相同的官方实现 |
| 站点路径与运行环境 | pilot.env、sandbox.env、self_check、new_run、run_service、eval_system、reader model 路径 | 使用官方相对路径、占位符与环境变量，保留隔离、自检和模型配置功能 |
| 模型服务与续作 | registry、run_agent、harness/common.sh、preflight | 使用官方公共 API 配置及通用健康检查；旧站点的 Windows 私有桥接、动态 token 刷新和停钟代理留在原实验环境 |
| 协议与发布清理 | run.sbatch、render_prompt、tasks/registry、旧 answer-v1 入口 | 使用 fixed-evidence-v1；九任务注册及正式版数据路径与官方发布一致 |
| 审核提示、注释、命名 | judges 提示、README、kgqa、agent_segments | 使用公开版 AutoRAGBench 文本；审阅差异中的文本与代码变更分别登记 |
| 旧站点运维与探针 | mac.sh、submit.sh、pool/sweep/probe、旧独立 build/eval/judge jobs | 统一使用官方单作业入口；原卡池、代理、记录、GPU 作业均由原实验目录继续管理 |
| 旧任务及 pilot 资源 | popqa、旧 MuSiQue prepare/score、example、README_task、旧 audit/checks | 保留正式任务实现与 fixed-evidence 审核链，避免混入 pilot 评分和数据流程 |

原实验针对绝对路径、外部 Python/vLLM 只读绑定及本机凭据代理的修复依赖原站点布局。此包使用仓库内 `envs/`、`models/` 和官方配置完成这些依赖的定位。运行时仍由官方 preflight 验证实际沙箱、GPU、CLI 和自检链。已有孤儿自检清理、端口选择、续作与文件系统拷贝处理在官方代码中保留。

## 准备环境

运行平台为 Linux + Slurm，安装步骤及依赖版本见 `README.md`、`requirements/`、`scripts/install_envs.sh`。

```bash
bash scripts/install_envs.sh vllm
bash scripts/install_envs.sh rag-base
singularity build envs/images/rageng.sif docker://python:3.12-bookworm
cp .env.example .env
```

在 `.env` 配置本人 `DEEPSEEK_API_KEY`，按照 `docs/agents.md` 安装相应 Agent CLI。模型放到 `models/`，数据由官方渠道下载后放到 `data/formal-v2/` 和 `hidden/formal-v2/`。`python scripts/check_data.py --sha256` 校验正式数据。运行目录位于无空格路径，Slurm 工具应在 PATH 中。

## 审核 CLI 的目标平台安装和检查

DeepSeek 开发任务的审核阶段使用 Codex CLI。开发 CLI 正常启动后，审核 CLI 仍需独立验证。在运行实验的 Linux 平台安装完整 Codex 包，npm 会选择对应 OS 和 CPU 的原生依赖。默认版本为论文环境的 `0.162.1`，可传入需要复现的明确版本。

```bash
bash scripts/install_codex.sh 0.162.1
bash scripts/check_judge_runtime.sh
```

安装入口显式启用 npm optional dependencies，并验证主机与审核沙箱内的启动。复制现有运行时后也应执行检查，特别是从不同 OS 或 CPU 平台迁移时。只复制 `@openai/codex` 的 JavaScript launcher 可能遗漏同级原生包，例如 `@openai/codex-linux-x64`。检查使用审核的精确部署路径、只读绑定和干净环境，执行离线 `--version`，失败返回平台错误。它覆盖开发预检、手工审核和 `--eval-only` 恢复入口。审核模型连接和实际判断仍由现有审核流程完成。

完整依赖已存在时，错误展开入口符号链接也会产生同样的缺包错误。2026-12-21 的部署故障属于这一情况。npm 的 `bin/codex` 应指向包内 launcher；复制时保留符号链接（例如 `cp -a` 或 Python `shutil.copytree(..., symlinks=True)`），并在目标沙箱再次运行检查。

新回归测试可通过 `python -m unittest scripts.test_judge_runtime` 运行，覆盖完整运行时、原生依赖缺失、CLI 缺失、符号链接被展开、隔离环境及调用入口。符号链接测试在无法创建符号链接的系统上明确跳过。

## 三任务入口

每次使用独立 run ID。以下命令准备任务并打印其提交命令，随后根据本人已获授权的 partition 提交。

```bash
bash scripts/prepare_baseline.sh baseline-qasper-001 qasper
bash scripts/prepare_baseline.sh baseline-musique-001 musique
bash scripts/prepare_baseline.sh baseline-multihop-001 multihop_rag
```

例如 QASPER 的官方提交命令为

```bash
export RAGENG_ROOT=$PWD
export RAGENG_DATA_VERSION=formal-v2 RAGENG_EVAL_PROTOCOL=fixed-evidence-v1
export BUILD_SECONDS=21600 EVAL_SECONDS=14400
sbatch -p YOUR_PARTITION --gres=gpu:1 --cpus-per-task=12 --mem=240G --time=12:00:00 \
  slurm/run.sbatch baseline-qasper-001 dsh-deepseek-reprompt
```

每项由同一官方作业完成开发、冻结、审核和五读者评测。已有 run ID 会被准备入口拒绝，准备命令可用于新 run；运行状态和补评遵循官方记录与 `--eval-only` 约束。此仓库仅提供代码，数据、模型、实际密钥、内部代理和运行记录由运行环境配置。

## 复验

```bash
python scripts/verify_baseline.py
python -m unittest multireader.test_contract multireader.test_ports multireader.test_efficiency multireader.test_build_status traces.test_agent_segments
python gateway/test_gateway.py
```

核验记录写在 `docs/baseline-alignment.json`。Windows 已通过 18 项单元测试及 Python 编译检查，116 个上游 shell/sbatch 文件和新增准备脚本通过 Bash 语法检查。Linux CPU 网关与 evaluator 端到端测试通过，包括限额、异常退出及重启。三任务准备脚本在 Linux 使用合成数据走完官方 `new_run.sh`，确认空工作区、原 train、21600 秒、重名拒绝及非法 ID 拒绝。Windows 的 evaluator 子进程依赖 Linux 启动脚本，因此其完整链路在 Linux 验证。
