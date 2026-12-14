# dev3 入口：本地开发状态

`scripts.reset_dev3_ready` 提供 `selfcheck`、`reissue44`、`locate`、
`noninterference`、`all`。不带 `--execute` 仅计划，不加载模型或写运行目录：

```sh
python -m scripts.reset_dev3_ready all --config docs/project/DEV3_READY_CONFIG_EXAMPLE.json --run runs/dev3_ready --resume
python -m scripts.reset_dev3_ready selfcheck --help
```

示例中的路径和 revision 均是占位符，不是可运行配置。复制到私有位置并填写实际值；
数据及对话不提交 Git。`events` 为 `{item_id: [EventPlan, ...]}`，须包含原始历史的事件
计划和每个既有更新句。44 条由原始 441 文件
和历史 a-or-b 规则确定，不手写或按新门控重划。65 条从发布版重新生成并与原私有参考
核对。`thresholds` 是用户在看到自检输出前批准的 JSON，字段是整数 `nonzero`、`zero`；
2026-12-14 用户在任何自检输出前批准每家 `nonzero` ≥18/20、`zero` ≥24/26；运行前
应将 `{"nonzero": 18, "zero": 24}` 写入私有文件并绑定到两家自检身份。若移除
`thresholds` 字段则自检只报告结果，不能用于重出放行。

2026-12-14 更正：旧自检文件在撤回前已移除目标，只用于追溯 ID、原句及正负标注。
执行自检和重出均须在配置中设置 `selfcheck_fixture`，指向下列命令生成的私有文件。
`$CHECK_EVENTS` 是自检 46 题的完整历史事件映射，不能用重出 44 题的 `events` 替代。
按实际消息位置回放，非零答案改用当前列表中的目标编号。输出摘要必须与固定值一致。

```sh
python -m scripts.reset_dev3_selfcheck_replay --original "$ORIGINAL" --manifest "$MANIFEST" \
  --events "$CHECK_EVENTS" --output "$CHECK_FIXTURE"
```

新运行必须用独立的 `$RUN`。旧自检、诊断票均不得搬入新目录。两家使用同一份回放文件，
收题与自检共用 `build_active_judge_prompt`，数值通过线和严格数字解析不变。

拿到 SSH、资源许可、数据及经批准的阈值后，核对 GPU、环境、路径、revision 和本机代码，
再执行下列命令；进程会使用离线本地权重：

```sh
RESET_ALLOW_LOCAL_MODEL=1 python -m scripts.reset_dev3_ready all --config "$CFG" --run "$RUN" --resume --execute
```

同样可把 `all` 换成四个独立阶段。`all` 顺序为 Gemma 自检、Qwen 自检与首轮重出共用
Qwen、Gemma 复核和必要的重试；重出每轮将缺失生成与判官票分别批量提交。随后每个行为
模型分别共用权重完成定位/生成和误伤。独立 `selfcheck` 需配置回放文件、GPU 和判官模型；
两家完成后输出各家统计和从断点重建的共同正确数。
定位与误伤独立执行时复用相同阶段断点格式，但分别加载模型。每阶段的私有清单和逐条
结果位于 `$RUN` 下对应的 `selfcheck/`、`reissue/`、`locate/`、`noninterference/`；
汇总不含私有对话。若中断，先核对进程和断点，再加 `--resume`；已发布数据不会覆盖。

## 下载与计算交错

确认某一家的完整固定 revision 权重和环境就绪、且 GPU 已获授权后，可不等另一家下载：

```sh
RESET_ALLOW_LOCAL_MODEL=1 python -m scripts.reset_dev3_ready selfcheck --family qwen --config "$CFG" --run "$RUN" --resume --execute
RESET_ALLOW_LOCAL_MODEL=1 python -m scripts.reset_dev3_ready selfcheck --family gemma --config "$CFG" --run "$RUN" --resume --execute
```

这两条单卡串行；每条仅依赖该家模型，不输出联合统计。两家完成后运行 `selfcheck`
可从断点重建联合统计，无需重新推理；要重出仍需预先绑定并通过批准的门限。第一家
自检可与另一模型下载、历史数据恢复并行；下载和哈希的磁盘带宽争用需实测。
新版发布后可先运行已就绪的行为模型，定位和误伤共享一次加载：

```sh
RESET_ALLOW_LOCAL_MODEL=1 python -m scripts.reset_dev3_ready locate --family qwen --with-noninterference --config "$CFG" --run "$RUN" --resume --execute
```

`--family mistral` 同理；不指定时仍为 Qwen → Mistral。单独入口需要重新加载模型，
并不实现下载监控或双卡并发调度。完整下载、分片清单和固定 revision 须在运行前自行
核验；程序检查模型文件存在和字节身份，不能凭一个权重文件证明下载完整。

重出首轮保持贪心；第 2–10 次仅出题使用温度 0.7、按运行种子/题 ID/轮次固定的逐题
种子，判官始终贪心。种子与策略纳入断点身份；只补缺项时每题种子不随批次位置改变，
但不能保证不同硬件或推理内核的逐字确定性，也不保证不同次一定产出不同句。策略变更
不能续接旧断点；不得更改原来的词法和双盲收题门槛。

默认每次仍完整哈希模型文件。确认下载结束且模型快照在整个运行期间不可修改、底层
文件系统的 inode/时间戳可靠时，可在私有配置中显式添加
`"immutable_model_cache": "runs/private_model_hash_cache"`（位于模型目录之外）。首次
读取完整字节，后续按路径、文件清单、设备、inode、大小、修改/状态时间和符号链接状态
验证后复用；变化时重新计算。缓存和断点须保持私有和可信；元数据不是内容真实性或
防恶意篡改证明，不能用于不可信、可变或元数据不可靠的网络文件系统。禁用该配置可
强制重新哈希；不删除既有缓存或资产。缓存不证明下载与上游一致。

## 未完成的验证与限制

- 已恢复 441 条、历史事件和 detector 归档并验证 44 条回放。当前定位对相同历史的本阶段
  断点复用；**尚未导入旧 P13 detector 断点**，缺项通过 HF
  forward 重新计算。
- GPU、真实模型模板、Mistral 单 token 路径已完成 smoke，跨机恢复尚未实测。
- 尚未实现阶段结束的远端推送及远端摘要核验；不要把本地状态当作已同步。正式 core3
  和 sealed 阶段不在此入口，仍分别需要 `APPROVE_CORE3` 和 `APPROVE_SEALED`。
