# 基础版 Agent 加并行 test

这个分支保留一个原版 Agent、一个可编辑的工作区和原来的开发时限。增加的工具只评测当前工作区的副本。Agent 读完汇总结果后，自己选择、恢复并交付文件。控制器不会选最高分、回写代码或延长预算。开发时可以先做一个有竞争力的 v0，再让不同改动的完整评测相互重叠。

## 在共享文件系统上更新部署

并行 test 的宿主进程和 Agent 里的 `task/self_check` 都会用到 `evaluator.py`。Agent 通过[单文件只读挂载](../../agents/run_agent.sh)访问它。运行中用重命名、覆盖安装或切换 Git 版本更新这个文件，可能让旧容器报 `[Errno 116] Stale file handle`。宿主进程仍能打开新文件，所以即使异步 test 出分，原自检仍可能失败。

- 保持已启动作业的部署目录不变，直到开发、审核和终评结束。更新代码时另外准备独立目录，在那里生成新 run ID，隔离工作区、测试缓存和终评输出。仅换 run ID 仍会共用同一份评测脚本。
- 在同一台宿主机上，可用下面的命令记录并复核文件身份和内容。清单应放在 Agent 无权写入的私有记录目录中。比对通过只能说明宿主文件未变。还需核查计算节点沙箱内的自检预检与实际执行记录。

```bash
# 在已准备好的部署根目录执行，RUN 指向本次新建的运行。
checkdir="records/${RUN:?set RUN}/test_only"
test -d "$checkdir" || exit 1
capture_evaluator_identity() {
  stat -Lc '%d %i' evaluator.py &&
    sha256sum evaluator.py selfcheck/self_check "runs/$RUN/task/self_check"
}
# 启动前只写一次，保留最初的文件身份。
( set -C; capture_evaluator_identity > "$checkdir/evaluator.identity" ) || exit 1
# 在后续检查时仅执行下面的比对，沿用上面的变量和函数。
capture_evaluator_identity | diff -u "$checkdir/evaluator.identity" -
```

若有挂载失效，记录受影响的任务、部署时间和原始审核结论。保留原快照与日志。需要重新开发时使用相同的公开数据划分和预算，从新工作区启动并再次走完整审核。补做终评无法恢复开发阶段缺失的自检反馈。

## 准备和运行

先按照仓库根目录的安装说明准备 formal-v2 数据、固定模型、Agent 和评审环境。以下命令需要已配置的 Linux 集群、作业独占的一张 GPU、Singularity 或 bubblewrap。使用新 run ID。

```bash
export RAGENG_ROOT="$(pwd -P)"
RUN=test_only_mhr_01
RAGENG_TEST_ONLY=1 bash scripts/new_run.sh "$RUN" multihop_rag
sbatch -p YOUR_PARTITION --gres=gpu:1 --cpus-per-task=12 --mem=240G --time=12:00:00 \
  slurm/run.sbatch "$RUN" dsh-deepseek-reprompt
```

开关只在创建运行时使用。准备脚本在私有记录目录写入划分清单，后面的启动入口根据清单启用接口。未打开开关的基础版保持原始训练集和提示词。已有运行不能就地切换。验证服务直接使用本仓库的评测器和共享的 Qwen，不需要部署 ABC 目录或补丁。

## 可选的双读者开发评测

R03 同时使用两位小模型。将本地 Llama 3.2 1B Instruct 权重和分词器放在 `models/Llama-3.2-1B-Instruct/` 下，使用支持 Unix socket 的 vLLM。新建运行时用以下命令代替上面的单读者准备命令，随后照常提交作业。

```bash
RAGENG_TEST_ONLY=1 RAGENG_TEST_AUX=1 bash scripts/new_run.sh "$RUN" multihop_rag
```

[双读者提示词](dual.md) 会提醒 Agent 用两种模型试验不同候选。生成 `test_only/dual.json` 后，构建服务在开发计时前检查额外模型和真实生成。Llama 使用私有 Unix socket，按整卡显存的 14% 启动，Qwen 的配置保持原值。服务启动后再测可调度显存，运行 `capacity` 查看当时的并发额度。观察到的单读者并发上限不能直接套用。

每个候选只检索一次，仍由原版 Qwen 读者先回答。辅助读者复用同一题号下经核验的原始聊天消息与生成参数，使用相同任务评分器。两种模型的聊天模板和分词不同。检索错误或超限的题对两者均计零分，少量生成截断按各自的无效回答计入原分母。双读者缺一份完整成绩、题号不一致、服务异常时不会返回有效分。

| 返回值 | 含义 |
| --- | --- |
| `score`、`n_invalid` | 原 Qwen 开发分和无效数 |
| `weak_score`、`weak_n_invalid` | Llama 1B 开发分和无效数 |
| `mean_score` | 两者分数的等权平均，供 Agent 参考 |
| `same_snapshot` | 同一快照重复成功时，给出各分数的最低值与最高值 |

Agent 自行决定保留哪份工作区。原 `self_check` 仍使用 Qwen。正式五读者、审核、隐藏题和冻结入口均沿用原设置，辅助模型不参加正式评分。

开发测试通过 `--fresh-admin` 为每次网关计时的打开和关闭建立独立连接。这样检索接近空闲连接超时时不会复用旧连接。控制请求不会自动重试，失败的部分结果不计分。正式评测和自检沿用默认连接方式，每题预算不变。

## R04 同题比较和交付核对

R04 沿用双读者和固定开发集。下面三个命令不额外运行模型。新建任务时同时开启三个开关。

```bash
RAGENG_TEST_ONLY=1 RAGENG_TEST_AUX=1 RAGENG_TEST_PAIRED=1 \
  bash scripts/new_run.sh "$RUN" multihop_rag
```

Agent 可在开发期间使用这三个命令。

```bash
"$TASK_DIR/test" shortlist
"$TASK_DIR/test" compare t0001 t0002
"$TASK_DIR/test" verify t0002
```

- `shortlist` 按文件清单摘要合并重复评测，列出均分前三个版本和两位读者各自的第一名。排序按同一快照有效测试的均值，分数相同时取先提交的版本。返回的 ID 是该快照第一条有效测试，`mean_range` 给出重复测试的均分范围。
- `input_overlap` 逐对比较入围快照各自的首次有效测试，最多返回 10 对。`changed_inputs` 是两次都有读者请求且内容变化的题数，分母为 `comparable_inputs`。只有全部题都可比且没有变化时，`identical_inputs` 才为真。缺失或不一致的归档用 `unavailable` 标明。排名和交付权保持不变。如果高分方案只在极少数题上改变了读者输入，建议另留一份结构不同的强候选，在其他可见样例上核对。单纯调整格式也可能改变输入。
- `compare` 使用指定的两次有效测试，将相同题号对齐。每个读者和双读者均分均返回第二次减第一次的分差、配对标准误和近似 95% 区间。分数范围为 0 到 1。无效题按原分母计零。双读者先逐题平均，QASPER 以论文为聚类单位，其他任务以题为单位。区间按正态近似计算，未校正多次尝试、模型随机性或跨题集变化。区间跨零时，建议用独立的公开训练样本和复测结果再判断。
- `changed_inputs` 统计两次都发给读者、但完整请求摘要不同的题数，分母为 `comparable_inputs`。仅当所有题都有请求且全部一致时，`identical_inputs` 才为真。即使代码改动，实际读者输入也可能没变。
- `verify` 在沙箱内按快照规则重新计算当前工作区的文件路径和字节摘要。只读，成功返回 `files_match=true`，不匹配时返回 `false` 并以状态码 1 退出。核对前停下写文件操作。权限、空目录、启动及检索功能仍需另外检查。对最终工作区执行原版 `self_check`，保持交付文件不变。

比较仅提供开发集汇总。宿主机在私有的 `test_only/comparisons.jsonl` 中记录成功的比较与短名单请求。`verify` 通过已有 `status` 查询完成，无需上传文件。详见 [R04 提示词](paired.md)。

### 重复测试与可见训练题诊断

本分支在 R04 冻结后为配对模式新增两个选项。原版命令、分数定义、数据划分和交付方式保持不变。

```bash
"$TASK_DIR/test" compare t0001 t0002 --snapshot-mean
"$TASK_DIR/test" compare t0001 t0002
```

- 启用 `--snapshot-mean` 时，两个编号代表两份不同的文件快照。按文件摘要收集当前所有有效复测，每道题、每位读者先对复测取均值，再按题配对。与 `shortlist` 使用的均分一致。同一道题的复测不增加样本量，QASPER 仍按论文聚类。区间只反映题目抽样波动，未涵盖复测和反复选版的不确定性。已标为有效的复测若丢失成绩或请求记录，本次比较会报错。
- `reference_repeats` 和 `candidate_repeats` 分别是快照的有效测试次数。只要某一次请求摘要缺失，该题计入 `missing_inputs`。其余题若同一侧复测的请求有变化，计入 `varying_inputs`。剩下的题构成 `comparable_inputs`，其中跨快照请求不一致的题数为 `changed_inputs`。这些输入统计不改变评分分母。
- 不带参数时仍比较指定两次提交，可用于检查同版复测的波动。所有结果均以第二项减第一项。若还有复测未完成，等它结束后重新取得短名单、重新比较。

已有的 `self_check` 在可见训练题上完成后，从它最后打印的 `predictions.jsonl` 路径找到同目录下的 `evidence.jsonl`。可用以下方式核查原始检索结果。示例中 `OUT` 是该次自检的输出目录，`N` 是预期题数。

```bash
"$TASK_DIR/test" evidence --expected "$N" < "$OUT/evidence.jsonl"
```

- 该命令只在 Agent 沙箱内运行。它从标准输入读取含 `qid` 和 `passages` 的 JSONL，按编号匹配当前任务可见的 `train.jsonl`。不连接宿主服务，不读取留出题或正式题，不运行模型。重复编号、未知编号、空样本和样本数不符均报错。省略 `--expected` 时只检查实际输入，无法识别遗漏。对比两个版本前应选同一批公开样例，确认题量和 `sample_sha256` 相同。
- 对有支持文档标注的题，`all_support_docs` 显示前四段和全部段落覆盖所有标注文档的比例。文档命中不保证取到了正确段落。对 CWQ、WebQSP、MuSiQue、NQ-Open，`answer_mention` 显示前两段和全部段落中出现任一答案写法的比例。用 Unicode 规范化、大小写折叠和连续完整词匹配，标题和正文分别匹配。无相应标注时省略该指标，各项分母为字段内的 `n`。不要用这些指标替代读者得分或推测隐藏题标签。
- 返回的 `stage=raw_retrieval` 表示读者装入上下文之前的检索输出。超预算或检索出错的题按无证据处理，仍计入相应分母。成功但未返回段落的题另计为 `empty`。`above_packing_char_budget` 仅提示超过固定打包字符上限的题数，实际读者还受分词长度限制。这个命令无法验证语料出处或替代正式审核。

### 检查复制后的模型文件

本分支在 R04 冻结版本之后增加了本地检查。启用配对模式时，`submit` 会把常见的零字节模型文件警告写到标准错误，原有标准输出和提交行为保持不变。希望在请求排队前停止，可以加上检查参数。

```bash
"$TASK_DIR/test" submit rerank-v1 --check-model-files
```

发现空文件或无法完成检查时，这条命令在沙箱内退出，不会分配测试编号或占用评测资源。检查范围是工作区内的常规文件，包括 `*.safetensors`、`pytorch_model*.bin`、`config.json`、`tokenizer.json` 和 `tokenizer_config.json`。只读取文件元数据，最多显示八个相对路径。它发现不了文件缺失、内容截断但长度非零、提交中的并发写入或模型格式错误。复制命令报错后应停止提交，核对完整备份的大小和摘要，再恢复并运行原版自检。

## Agent 怎么用

```bash
T="$TASK_DIR/test"
"$T" capacity --cpu 2 --ram-mib 16384 --gpu-mib 8192
"$T" submit v0 --cpu 2 --ram-mib 16384 --gpu-mib 8192
# 提交命令返回后可以继续修改工作区。示例中的各次提交之间需要实际修改候选。
"$T" submit rerank --cpu 2 --ram-mib 16384 --gpu-mib 8192
"$T" submit context --cpu 2 --ram-mib 16384 --gpu-mib 8192
"$T" status
"$T" status t0001
"$T" wait t0001
```

- `capacity` 显示总预算、当前余量、同规格候选的理论上限 `ceiling.slots`、此刻还能启动的份数 `now.slots` 及排队所缺资源 `waiting_for`。实际吞吐还会受读取索引、共享生成器和 GPU 算力影响。
- `submit` 等独立副本完成后返回 ID。复制期间应保持工作区稳定。多个评测可以同时运行，复制同一可写工作区时一次只接收一份。副本中只接受普通文件和目录。工作区内的程序和索引应使用可迁移路径。保留版本时把备份放在 HOME 下，避免递归进入后续副本。
- `status` 显示候选的阶段、资源请求和聚合结果，`wait` 等指定评测结束。成功时返回原生指标和分数（0 到 1）、平均检索秒数、题数、无效数。覆盖不全、题集变动、读者异常、全部无效和资源超额都没有可用分数。少量候选错误与生成截断按原评分器保留在分母中。逐题预测、日志与答案只在宿主机保存。
- 相同文件清单有多次有效评测时，`status` 和 `wait` 额外显示 `same_snapshot` 中的次数、最低分和最高分。即使温度为 0，共享读者也可能产生不同输出。微小差异影响最终选择时，可在资源空闲时串行复测并对照自己的标注样本。复测由 Agent 决定。
- `copy_failed` 时检查入口文件、软链接、特殊文件和复制期间的并发写入。`gpu_exceeded` 或 `ram_exceeded` 时核对实际峰值后重新提交。申请显存不含共享 Qwen。仅用 CPU 的检索器可显式设为 0。
- 先用自己留出的有标签样本定位问题。每轮从同一份可靠的代码出发，分别修改召回、重排或证据压缩，提交后继续做下一个候选。根据多轮结果合并有效改动，最后自己把选定版本放回 WORKSPACE，并执行原版 `self_check`。不要中止评测或自检进程。

## 为什么能并行

每份候选拥有独立工作区、CPU 亲和性、临时目录、隔离网络、Unix socket 和计量网关，复用同一张卡上常驻的 Qwen。评测器使用 `POST /retrieve`，随后校验语料、调用原版固定读者并按原任务评分。每次提交都评估完整留出集。

相同规格的检索器并发上限可由总 CPU 核数、主存、显存分别除以单份申请后向下取整，取最小值。显存申请为 0 时不计算显存这一项。CPU 取当前作业的绑定核，主存参考 Slurm、节点可用量和 cgroup v2 余量，显存取共享模型启动后的空闲量减去 4,096 MiB。派发时还检查 2,048 MiB 的主存和显存余量。已经实际占用的内存不会再次从空闲量中扣除。资源限制依靠进程树采样，不能阻止两次采样之间的瞬时峰值。

检索结束且确认服务子进程已退出后，释放该候选的检索显存与多余 CPU，只保留一个核及原主存预算，用于证据核验和读者评分。此时下一份检索可与读者阶段重叠。Agent 可同时修改下一版，不会启动额外开发 Agent。公共模型的排队会影响耗时，比较候选时也应看分数和无效数。

## 数据和可比性

开发 test 从公开训练集按规范化问题分组并用固定种子排序，复用已有实验的划分规则。下表是目标数，边界重复问题整组留出，实际题数与 SHA-256 写到 `records/<run>/test_only/split.json`。该目录不挂载到 Agent 或候选服务中。

| 任务 | 留出题数 | 任务 | 留出题数 |
|---|---:|---|---:|
| QASPER | 720 | MuSiQue | 2,000 |
| MultiHop-RAG | 400 | PubMedQA | 250 |
| NQ-Open | 2,000 | HotpotQA | 2,000 |
| FEVER | 2,000 | WebQSP | 600 |
| CWQ | 2,000 | | |

相比原版，Agent 可见训练题减少，且可反复查询同一留出集。开发分可能过拟合这一批题或 Qwen，不能代替正式得分。正式隐藏数据的使用、工作区冻结、四项审核与五读者终评仍由原入口处理。Agent 退出或开发时间用尽就关闭未完成的 test。正式 `--eval-only` 跳过整个开发工具。运行历史保留于 `records/<run>/test_only/events.jsonl`，评测临时副本用完即清理。

## 代码与验证

- [提示词](prompt.md) 与 [客户端](client.py) 给 Agent 使用。[准备脚本](prepare.py) 生成可见训练集与隔离的 test。
- [宿主入口](host.py)、[快照](snapshot.py)、[队列](manager.py)、[资源计算](resources.py)、[评测进程](worker.py) 构成 test 接口。
- 复用 `methods/abc_parallel/live` 中的划分、文件清单、隔离验证和读者适配工具。未启用版本树、经验库、并行构建或自动选版。

```bash
python3 -B -m unittest discover -s methods/test_only/tests -v
python3 -B -m unittest discover -s methods/abc_parallel/live
python3 -B scripts/verify_baseline.py
```

这些离线测试无需 GPU 或访问数据集。正式运行还需要核对计算节点上的沙箱、GPU 和模型服务。
