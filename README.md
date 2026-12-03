# simai-measure

面向大模型分布式训练实测校准的**低扰动测量、NUMA 绑核启动与 SimAI 采集工具库**（v2.0）。

本仓库是 `train_sim` 工作区中实机测量与采集底座的**唯一真源（Single Source of Truth）**，统一收编了 Stage 1–2 验证通过的核心能力：
- 宿主 112 核硬件 PMU IPC 洁净度扫描与安全 GPU 保活清场（`env_audit.py`）
- Rank 感知本地 NUMA + 主物理核启动器，默认 `local_wide`（`numa_rank_exec.py`）
- 冻结输入五档分层采集框架：`baseline` / `light_ts` / `nsys_sym` / `shape` / `timing`，含 `pre-FB barrier`、GA 逐微批切片、GDN Zero-D2H 图安全兼容与 `vision_recompute` 归因（`frozen_step.py`、`train_capture.py`、`compat_gdn_zero_d2h.py`）
- 单/双路 TP4 隔离调度与本地 NVMe → NAS/CPFS 原子归档脚本（`scripts/run_train.sh`）
- 对称 CUPTI（`nsys_sym`）SQLite 机理自动解析器（`parse_nsys_sym.py`）
- **Profile-based SimAI Workload 生成、GA 展开、双后端回放与流级校验器（`profile_workload_gen/`）**

---

## 目录结构

```text
simai-measure/
├── README.md
├── pyproject.toml
├── simai_measure/
│   ├── __init__.py               # 版本号 (__version__ = "2.1.0")
│   ├── env_audit.py              # [A1] 112 核 IPC 扫描 + 安全清场 gpu_tensor_bench/gpu_burn
│   ├── numa_rank_exec.py         # [A2] 动态拓扑 Rank 感知 NUMA 绑核启动器（默认 local_wide）
│   ├── compat_gdn_zero_d2h.py    # [A3] GDN Zero-D2H 图安全兼容补丁（原生支持时自动跳过）
│   ├── frozen_step.py            # [A3] 统一冻结步封装与多档采集（Megatron-Bridge step_func 入口）
│   ├── train_capture.py          # [A3] shape/timing 轨迹归属（含 NVTX 转义与 recompute joint_bwd 修复）
│   ├── parse_nsys_sym.py         # [A5] 通用对称 CUPTI SQLite 机理分析 CLI
│   ├── profile_workload_gen/     # [B3/B4] Profile -> parsed-profile -> workload -> 双后端回放 -> check
│   │   ├── encode.py             # parsed-profile 转 GA=1 SimAI workload.txt（含 M1 守恒）
│   │   ├── replay.py             # GA 显式展开 + 优化版 ns-3 (-t 1) / Analytical 本地 overlay 回放
│   │   ├── check_ns3_flows.py    # 层/计算/流/字节守恒 + 16-bit 源端口回绕 FIFO 4-tuple 校验
│   │   └── cli.py                # 统一 CLI: parse / encode / fold / replay / check
│   ├── build_cases.py            # 冻结 packed sequence 构造与 manifest 校验
│   ├── packs.py                  # 冻结 pack.pt 读写与视觉容器重建
│   ├── model_checks.py           # 首步输入回执与跨 rank 一致性断言
│   ├── isolation.py              # packed sequence 跨题隔离审计
│   ├── parse_capture.py          # shape/timing SQLite + Kineto 账本解析与 M1 计算守恒校验
│   ├── run_sim.py / backend_gate.py / calibrate.py / compare_replay.py / report.py
│   └── ...                       # 保留 Stage 1 兼容脚本与工具
├── scripts/
│   └── run_train.sh              # [A4] 通用单/双路 TP4 训练调度与原子归档模板
└── tests/
    └── test_selftest.py          # 纯 CPU 回归单测
```

---

## 环境与导入方式

在工作区根目录 `train_sim/` 中已建立相对软链 `simai_measure -> simai-measure/simai_measure`，因此以下三种方式均开箱即用：

```bash
# 方式 1：沿用工作区 PYTHONPATH（与 Megatron-Bridge recipe_runner.py 完全兼容）
export PYTHONPATH="/opt/train_sim${PYTHONPATH:+:$PYTHONPATH}"

# 方式 2：直接指向本仓库
export PYTHONPATH="/opt/train_sim/simai-measure${PYTHONPATH:+:$PYTHONPATH}"

# 方式 3：在容器独立 venv 中以可编辑模式安装（注册 simai-* CLI 命令）
/opt/venv-tf523/bin/pip install --no-deps --no-build-isolation -e /opt/train_sim/simai-measure
```

> 推荐搭配已持久化的离线容器环境 [`../env/q35-tf523/`](../env/q35-tf523/README.md)（`/opt/venv-tf523/bin/python` + L20Y 预热 JIT 缓存）。

---

## 快速上手

### 1. 宿主洁净度审计与 GPU 清场（`env_audit`）

正式 GPU 测量前先清掉目标卡上的保活进程（严格保留 `gpu_tensor_watchdog.py` 及他人任务），再扫描全部主物理核硬件 IPC 确认无共租户 SMT 热核：

```bash
# 清理 GPU 0-3 上的 gpu_tensor_bench / gpu_burn（保留 watchdog）
python3 -m simai_measure.env_audit clean-gpu --gpus 0,1,2,3

# 全机主物理核硬件 IPC 扫描（< 4 s，发现 >1.15x 慢核可加 --fail-if-slow 阻断）
python3 -m simai_measure.env_audit ipc --out /tmp/host_ipc_probe.json
```

### 2. Rank 感知本地 NUMA 启动器（`numa_rank_exec`）

在 `torchrun --no-python` 拉起 Python 解释器与 CUDA Context **之前**锁定本地 NUMA 物理核与内存策略，确保 PyTorch 反向线程 `pt_autograd` 自动继承同域亲和性：

```bash
SIMAI_NUMA_MODE=local_wide \
  /opt/venv-tf523/bin/python -m torch.distributed.run \
    --standalone --nproc_per_node=4 --no-python \
    /opt/train_sim/simai-measure/simai_measure/numa_rank_exec.py \
    scripts/training/run_recipe.py --recipe qwen35_vl_9b_sft_config ...
```

| `SIMAI_NUMA_MODE` | 绑定策略 | 适用场景 |
|---|---|---|
| **`local_wide`**（默认） | 本地 NUMA 全部主物理核 + `--membind`（排除 SMT 兄弟核） | **生产与测量统一推荐**（共享机/独占机均最快最稳） |
| `local` | 本地 NUMA 按 rank 互斥切分主物理核 + `--membind` | 独占机窄片对照实验 |
| `unbound` | 不做 CPU/NUMA 绑定 | 退化基线对照（A 组） |
| `cross_r2` | rank 2 整进程绑远端 NUMA，其余本地 | 因果分离对照（C1） |
| `split_r2` | 全卡本地启动，仅把 `pt_autograd_<r>` 拆至远端 NUMA | 线程撕裂因果反证（C2） |

`SIMAI_NUMA_MEMBIND=on|off`独立控制内存策略，默认`on`。`off`只跳过内存绑定，CPU亲和性不变，并继承父进程内存策略；不代表强制解除已有绑定。`unbound`仍继承。numactl/syscall两条路径一致，显式绑定失败不降级；训练记录请求、应用与实际查询结果，查询不可用时明确为unknown。

### 3. 运行标准化 TP4 实测（`scripts/run_train.sh`）

在容器（`minimind-megatron-bridge-8gpu`）内运行，自动完成 slot 缓存隔离、`nvidia-smi dmon` 采样、本地 NVMe `/tmp` 运行、端到端完整性校验与原子归档：

```bash
# 例：在 GPU 0-3 (Slot 0) 跑 GSM8K-1024 GA=4 Local CUDA Graph + local_wide (light_ts)
bash /opt/train_sim/simai-measure/scripts/run_train.sh \
  /opt/train_sim/runs/<run-id>/results/gsm8k-1024/cg_ga4_lts \
  gsm8k-1024 cg_ga4_lts 4 local_wide light_ts 0,1,2,3 0 -- \
  model.gdn_gated_output_norm_fusion=true \
  model.cuda_graph_impl=local \
  'model.cuda_graph_scope=[attn,mlp]'
```

可选环境变量覆盖：
- `TOTAL_STEPS=11`、`MEASURE_START=6`、`MEASURE_END=10`
- `PRE_BARRIER=1`、`GDN_GRAPH_SAFE=1`、`DMON_ENABLE=1`
- `SIMAI_EXPECT_RECOMPUTE=null`、`SIMAI_EXPECT_VIS_RECOMPUTE=null`（如 8K 多模态降级设 `full`）
- `CPFS_FALLBACK_DIR=/cpfs_out/train_sim_runs/<run-id>/...`（NAS 写满时自动降级并留指针文件）

### 4. 解析对称 CUPTI 轨迹（`parse_nsys_sym`）

```bash
# 单文件解析
python3 -m simai_measure.parse_nsys_sym \
  --sqlite /opt/train_sim/runs/<run-id>/results/gsm8k-1024/cg_ga1_nsys_sym/timeline.sqlite \
  --steps 6..10 \
  --out /tmp/nsys_sym_one.json

# 批量 manifest 解析（JSON 列表，每项含 sqlite/label/steps 等字段）
python3 -m simai_measure.parse_nsys_sym \
  --manifest /tmp/nsys_manifest.json \
  --out /tmp/nsys_sym_summary.json
```

### 5. Profile-based Workload 生成、双后端回放与校验（`profile_workload_gen`）

默认自动使用已持久化的优化版 ns-3 二进制（`builds/simai/simai-ns3-1028f6e-v2.30-optimized-mtp`，单机 `-t 1` 并拷至 `/tmp` 执行）、支持实测时延表的 Analytical（`builds/simai/simai-analytical-239c11b-measured`）和冻结拓扑（`assets/topos/T1-l20y-4gpu-4plane.topo`）：

```bash
# 1. 从单微批编码目录展开 GA=1(native+folded)/4/8/16 workload
python3 -m simai_measure.profile_workload_gen fold \
  --src /opt/train_sim/runs/<run-id>/ledgers/gsm8k-4096/replay/diagnostics/rank-0 \
  --out-root /tmp/simai-out/gsm8k-4096 \
  --case gsm8k-4096 --gas 1,4,8,16 --include-native

# 2. 双后端回放（自动使用优化版 ns-3 -t 1 本地 /tmp 执行）
python3 -m simai_measure.profile_workload_gen replay \
  --replay-dir /tmp/simai-out/gsm8k-4096/ga1_native /tmp/simai-out/gsm8k-4096/ga1 \
  --backends analytical,ns3 --threads 1 --workers 2

# 3. 层/计算/流/字节守恒与 16-bit 源端口回绕 FIFO 校验 + 0.000 us 转码等价核验
python3 -m simai_measure.profile_workload_gen check \
  --replay-dir /tmp/simai-out/gsm8k-4096/ga1 \
  --control-native-dir /tmp/simai-out/gsm8k-4096/ga1_native
```

默认Analytical运行包支持实测表，提供表参数即可启用：

```bash
python3 -m simai_measure.profile_workload_gen replay \
  --replay-dir /path/to/new-replay-dir --backends analytical \
  --comm-latency-table /path/to/latency.csv
```

不传`--comm-latency-table`仍使用原公式模式；更新默认二进制不会自动选用任何模型的时延表。旧`simai-analytical-1028f6e-frozen`包保留，可用`--analytical-bundle`显式选择作公式回归。仅选择ns-3时不能提供表；双后端时表只影响Analytical。实际表副本、摘要和来源随结果归档，后端失败不能作为完整结果使用。已有成功结果仅在输入身份和归档完整性均匹配时复用；更换表内容、workload、二进制或相关参数需新回放目录，`--no-skip`不能覆盖不同身份的历史成功结果。

### 6. 集合通信测量（`collective_measurement`）

四个职责位于同一子包：`capture.py`由现有训练采集器调用；`benchmark_requests.py`生成微基准请求；`benchmark.py`执行原生nccl-tests；`latency_table.py`整理精确时延表。前两项消费/产出沿用parsed-profile语义，不另造workload编码器。捕获的placement仅证明ProcessGroup参数关系，Graph重放完整性不能由host hook推断，缺失字段明确记录。

```bash
# 无GPU：从collectives.csv或编码rows.csv生成去重请求。
# 历史文件无placement时必须显式声明目标及证据；已有证据不会被覆盖。
python3 -m simai_measure.collective_measurement plan \
  --events /path/to/rows.csv --output /path/to/requests.json \
  --ar-placement in_place --ag-placement out_of_place \
  --placement-evidence 'AR in-place / AG out-of-place benchmark contract'

# 在容器私有/tmp中构建固定v2.17.9；输出目录必须不存在。
bash scripts/build_nccl_tests.sh /path/to/nccl-tests-v2.17.9.tar.gz /path/to/new-native-bundle

# 必须事先获得资源授权；不会停止保活或未知任务。on/off不改变CPU绑定。
python3 -m simai_measure.collective_measurement bench \
  --requests /path/to/requests.json --bundle /path/to/new-native-bundle \
  --devices 0,1,2,3 --allocation 'resource-allocation-reference' \
  --numa-mode local_wide --numa-membind off --output /path/to/new-measurement

# 无GPU：验证原始样本并构建表；默认K50、五启动、最大跨度5%。
python3 -m simai_measure.collective_measurement summarize \
  --requests /path/to/requests.json --measurement /path/to/new-measurement \
  --output /path/to/new-latency-table
```

安装后的等价入口为`simai-collective plan|bench|summarize`。请求规划保留事件引用次数及native-small说明，关键语义不足或不同语义投影为同一Analytical键时阻塞。初版微基准支持单机AR SUM/AG，按完整逻辑张量bytes测量，不插值或近邻补点；AG严格检查每rank输入与完整输出。

微基准默认K50与K1各五次独立启动，按精确倍增尺寸合并启动，原始JSON/计时配置/设备与内存策略证据均保留。K50不是裸kernel时间或Graph重放时间。构表复核原始cycle和启动内中位数，再取跨启动中位数；不稳定主项只保存拒绝报告，不发布latency.csv。结果包含`latency.csv`、`summary.json`和`manifest.json`。

统一配置YAML及训练与微基准之间的profile适用性检查不在此版本引入；单次数据语义、正确性和重复运行身份检查仍执行。

针对性CPU测试：

```bash
python3 -m unittest discover -s tests -p 'test_collective_*.py'
python3 -m unittest discover -s tests -p 'test_numa_memory_policy.py'
```


---

## `SIMAI_CAPTURE` 采集模式说明

| 模式 | 插桩内容 | 典型扰动 | 推荐职责 |
|---|---|---|---|
| `baseline` | 仅在 `mb=0` 入 / `mb=GA-1` 出记录一对 CUDA Event，零 hook/零通信拦截 | `0%`（真值锚点） | 关键矩阵点零扰动验真 |
| `light_ts` | 逐微批阶段边界 + 集合通信 `(perf_counter_ns, vDSO sched_getcpu)` + 窗外线程/NUMA 遥测 | `< 1%` | 全矩阵主力采集 |
| `nsys_sym` | 关闭 Bridge profiler，由 `frozen_step` 对称调用 `cudaProfilerStart/Stop`（零 `emit_nvtx`） | CG 下 `~+7 ms` | 机理拆解（GPU Busy %、Graph/D2H 计数、`tail_max`） |
| `shape` | PyTorch Profiler 采集 tensor/collective shape | 重型（仅单步） | SimAI Ledger 账本构建（结构轮） |
| `timing` | Nsight + 逐模块/集合 NVTX 归属（含 `vision_recompute` `joint_bwd` 标注） | 重型 | SimAI Ledger 账本构建（算子计时轮） |

---

## 运行自检测试（纯 CPU）

```bash
cd /opt/train_sim/simai-measure
python3 -m unittest discover -s tests -v
```
