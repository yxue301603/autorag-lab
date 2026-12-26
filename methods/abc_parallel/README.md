# ABC 并行构建与封装测试接口

本目录保存 abc-sealed-test-20261226 的部署源码。基础协议固定于 AutoRAGBench 2c32821b363a5613548bda023e2412b6c1e6d57d。开发模型使用 deepseek-flash，服务标注 DS1214，精确不可变模型快照尚未核实。

## 实验流程

每任务六小时，从空工作区开始。A 支持历史快照派生和隔离分支，B 保存在线经验及聚合测试指标，C 检索冻结离线经验卡，每次最多三张卡，查询总次数开放。构建与测试按实际 CPU、RAM、GPU 资源准入，分支数、验证总次数和并发数均开放，沿用官方逐题预算。

从公开标注数据按规范化问题文本分组划出封装 test，重复问题归入同一集合。剩余数据由 Agent 自划 train/dev。test 题目、答案、逐题产物和日志留在宿主侧，接口返回原生任务分数、平均检索耗时及聚合计数。候选服务在无外部网络的沙箱运行，快照只读，独立 Unix socket 连接计量网关。

| 任务 | 封装 test 题数 |
| --- | ---: |
| QASPER | 720 |
| MuSiQue | 2000 |
| MultiHop-RAG | 400 |
| PubMedQA | 250 |
| NQ | 2000 |
| HotpotQA | 2000 |
| FEVER | 2000 |
| WebQSP | 600 |

结束时关闭新请求，排空已受理工作。完整 test 有效候选按分数降序、检索时间升序选版，再按完成时间和 ID 确定顺序。提前结束执行同一流程。封装 test 参与迭代选版，最终泛化成绩由独立官方隐藏集、审核和五读者评测给出。

## 文件

- live/forest.py、controller.py、version_queue.py 管理事务状态、快照、队列和资源准入。
- live/client.py 提供 fork、build、validate、freeze、remember、experience、cards、status、feedback。
- live/official_validation.py、sealed_reader.py 复用官方检索评估、固定读者及原生评分。
- live/test_contract.py 定义反馈白名单和选版顺序，runtime.py 负责开始、收尾和冻结。
- live/prepare_data.py 划分数据，catalog/cards_v2.json 保存冻结卡库。
- live/continuation.py 实现四卡两批自动接续与幂等登记。
- bench_overlay/ 保存相对仓库根目录修改的运行时文件，包含端口租约、身份核验、网关审计和 ABC 挂接点。
- source_manifest.json 记录发布源码的 SHA-256。

## 部署环境

部署及 Slurm 脚本保存本次 THU 路径、授权 allocation、worker 身份和前一轮 campaign 依赖。复用前在独立 campaign 配置自己的资源、路径、模型环境和 provider，并核实作业归属。campaign 结构包含 live、bench、catalog、jobs、sealed、data、provider、queues。

以仓库根目录作为独立 bench 的基础，将 bench_overlay 按相对路径覆盖到 bench。live/deploy_prepare.py 记录本次从已完成 baseline 环境准备的步骤。使用独立的新目录，保留 live/deploy_checks.py 和入口文件的可执行权限。已生成协议清单、已启动或包含终评输出的目录会拒绝重复初始化。若 Slurm 将每节点内存报告为 0，沿用本轮启动器的 240000 MiB 上限，实际可用量仍受节点测量限制。数据、模型、Python 环境、provider 证书和令牌由部署环境提供。发布包包含源码、卡库和说明，实验私有输入保存在运行环境。

首批 QASPER、MuSiQue、MultiHop-RAG、PubMedQA，依次接续 NQ、HotpotQA、FEVER、WebQSP。前项评测完成、作业退出且原 worker 恢复后接续。启动前检查源码数据清单、模型角色接口及真实 GPU 沙箱、生成、读者切换验收。

## 回归

在 live 目录执行九项跨平台测试。

```bash
python -m unittest test_test_contract test_sealed_forest -v
```

Linux 增加真实 Unix socket 反馈隔离测试。

```bash
python -m unittest test_api_privacy.ApiPrivacyTest.test_aggregate_feedback_does_not_expose_private_payloads -v
```

live/gpu_smoke.sh 依赖准备好的 campaign 和授权 GPU，覆盖真实鉴权生成、封装测试沙箱、官方读者及清理。

## 运行时修复 R1

每轮独立保存 hidden/multireader 输出。只有 formal-v2 输入目录可与上一轮共享。审核使用当前部署的代理和 CLI。封装验证在送入读者前执行正式证据检查，拒绝服务启动失败、题目覆盖不符和全题无效的尝试。旧验证保留原始数据，按相同规则复核后参与排序。已启动的旧控制器不自动重载调度修复。

在源码目录 methods/abc_parallel/live 下使用以下命令运行回归。Linux 的 Unix socket 测试需要可写的短临时目录路径。部署目录已有同级 bench 时可省略 PYTHONPATH。

```bash
PYTHONPATH=../../.. python3 -B -m unittest test_test_contract test_sealed_forest test_abc_release test_deploy_checks test_api_privacy.ApiPrivacyTest.test_aggregate_feedback_does_not_expose_private_payloads
```
