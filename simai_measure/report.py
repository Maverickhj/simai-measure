"""Render results from one experiment directory; absent evidence is not a pass."""
import argparse
import json
import re
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run',type=Path); p.add_argument('--inputs',type=Path,default=Path('inputs/simai-qwen35')); args=p.parse_args(); run=args.run
    out=['# Qwen3.5-9B SFT × SimAI 实验报告', '',f'运行 `{run.name}`。四卡 TP4，PP=DP=CP=1；BF16、SP 关、MTP=1，单步一个冻结 pack。配置来源：[环境](environment.txt)。', '']
    gate=load(run/'gate/summary.json')
    if gate:
        out+=['## 后端探针','',f"状态 **{gate['status']}**。1 ms 计算探针：Analytical {gate['compute']['analytical']['fwd_compute_us']:g} µs，ns-3 {gate['compute']['ns3']['fwd_compute_us']:g} µs。8 MiB TP4 AR 在测试参数 128 GiB/s 下的解析时间 {gate['analytical_ar']['csv_us']:g} µs；修复后 ns-3 首流启动时间差 {gate['override_delta_ns']} ns。[可复核证据](gate/summary.json)。",'']
    out+=['## 冻结输入','','| case | 题数 | 有效长度 | ΣLᵢ² | 监督 token | 图像 | 视觉 token |','|---|---:|---:|---:|---:|---:|---:|']
    for manifest in sorted(args.inputs.glob('*/manifest.json')):
        m=load(manifest);out.append(f"| {m['case']} | {len(m['rows'])} | {m['real_tokens']} | {m['sum_squared_lengths']} | {m['supervised_tokens']} | {m['image_count']} | {m['visual_tokens']} |")
    out+=['']
    text=load(args.inputs/'gsm8k-1024/manifest.json'); vl=load(args.inputs/'geometry3k-1024/manifest.json')
    if text and vl:
        out += [f"同为 1024 个位置，GSM8K 是 {text['segment_lengths']} 的纯文本；Geometry3K 是 {vl['segment_lengths']}，视觉网格 `{vl['image_grid_thw']}`，共有 {vl['visual_tokens']} 个视觉占位 token。这是输入差异，不是已测得的 ViT 耗时。",'']
    evidence=run/'decisions.md'
    if evidence.exists(): out += [evidence.read_text().strip(),'']
    lock=load(run/'calibration/locked.json'); hold=load(run/'calibration/holdout.json')
    if lock:
        out += ['## 独立通信标定','',f"Analytical `-nv` = {lock['analytical_nv_GiBps']:.2f} GiB/s；ns-3 每卡到交换机的等效链路 {lock['ns3_link_Gbps']:g} Gbit/s。[拟合记录](calibration/locked.json)。",'']
    if hold:
        out+=['留出尺寸不参与拟合。时间为 µs；通过区间 `sim/measured ∈ [0.8,1.25]`。','','| 操作 | dtype | bytes | 实测 | Analytical | ns-3 |','|---|---|---:|---:|---:|---:|']
        for k,a in hold['analytical'].items():
            b=hold['ns3'][k];out.append(f"| {a['op']} | {a['dtype']} | {a['bytes']} | {a['median_us']:.2f} | {a['sim_us']:.2f} ({a['ratio']:.3g}×) | {b['sim_us']:.2f} ({b['ratio']:.3g}×) |")
        out+=['',f"M2 独立留出门：{'通过' if hold['passed'] else '未通过'}。[原始单 rank 样本](calibration/rank_times.csv)；[逐点判定](calibration/holdout.json)。",'']
    out+=['## 训练与回放','','F/B 按同一步四个 rank 最大时间统计；单步采用无 profiler 的 Bridge iteration 时间。未生成回放时不填预测数。','']
    for s in (1024,4096,8192):
        for ds in ('gsm8k','geometry3k'):
            case=run/f'{ds}-{s}'; out += [f'### {case.name}','']; base=case/'baseline'; log=base/'train.log'
            if not log.is_file():
                out += ['按前置门未放行，未启动训练；冻结输入不代表已完成训练。' if s>1024 else '没有本轮基线日志；无可报告的实测单步。',''];continue
            out += [f'[基线日志]({case.name}/baseline/train.log)。','']
            receipts=[load(base/f'receipt-rank-{r}.json') for r in range(4)]; checks=[load(base/f'isolation-rank-{r}.json') for r in range(4)]
            out += [f"正式首步回执 {sum(bool(x) for x in receipts)}/4 份，通过 {sum(bool(x and x.get('passed')) for x in receipts)} 份；隔离检查 {sum(bool(x) for x in checks)}/4 份，通过 {sum(bool(x and x.get('passed')) for x in checks)} 份。",'']
            pre=[load(base/f'preflight-rank-{r}.json') for r in range(4)]
            if any(pre):
                out += [f"正式 1024 pack 的训练前 forward 实收检查：{sum(bool(x and x.get('passed')) for x in pre)}/4 通过（step 0，不是训练步）。[rank 0 实收张量与模块探针]({case.name}/baseline/preflight-rank-0.json)。",'']
            original=case/'attempts/pre-diagnosis-baseline/isolation-rank-0.json'
            if original.is_file():
                out += [f"[首次失败的未改动结果]({original.relative_to(run)})。补充的等长对照不替代原判据。",'']
            if receipts[0]:
                r=receipts[0];cs=r.get('boundaries',{}).get('cu_seqlens_q',[]);grids=r.get('image_grid_thw') or []
                if isinstance(cs,list) and cs and all(isinstance(i,int) for i in cs): out += [f"实收 {len(cs)-1} 段，{cs[-1]} 个真实 token，ΣLᵢ²={sum((y-x)**2 for x,y in zip(cs,cs[1:]))}；{len(grids)} 个图像网格，监督 token={r.get('supervised_tokens')}。",'']
            steps={int(k):float(t) for k,t in re.findall(r'iteration\s+(\d+)/\s*\d+\s*\|[^\n]*?elapsed time per iteration \(ms\):\s*([\d.]+)',log.read_text(errors='replace'))};fb={}
            for r in range(4):
                f=base/f'timing-rank-{r}.jsonl'
                if f.exists():
                    for line in f.read_text().splitlines():
                        v=json.loads(line);fb[int(v['step']),r]=v['fb_ms']
            if all(i in steps for i in range(4,9)):
                v=[steps[i] for i in range(4,9)];out += [f'第 4–8 次更新 wall time (ms)：{v}；中位数 **{median(v):.2f} ms**。','']
            pred=load(case/'comparison.json')
            if all((i,r) in fb for i in range(4,9) for r in range(4)):
                v=[max(fb[i,r] for r in range(4)) for i in range(4,9)];out+=[f'对应 F/B (ms)：{[round(x,3) for x in v]}；中位数 **{median(v):.3f} ms**。','']
                if pred:
                    for backend in ('analytical','ns3'):
                        ms=pred[backend]['workload']['total_us']/1000;out.append(f'- {backend} F/B 预测 {ms:.3f} ms，相对误差 {ms/median(v)-1:+.1%}。')
                    out+=['']
            for r,check in enumerate(checks):
                if not check or check.get('passed'): continue
                failed=[x for x in check.get('comparisons',[]) if not x.get('passed')]
                if failed:
                    worst=max(failed,key=lambda x:float('inf') if x.get('max_abs_error') is None else x['max_abs_error'])
                    out.append(f"- rank {r}：{len(failed)} 个比较超差；最大绝对差 {worst['max_abs_error']}（{worst['metric']}，{worst['pair']}）。[原始隔离检查]({case.name}/baseline/isolation-rank-{r}.json)")
                else:
                    out.append(f"- rank {r} 未通过：[隔离诊断]({case.name}/baseline/isolation-rank-{r}.json)。")
            out += [f'[逐行回放对照]({case.name}/comparison.json)。' if pred else '无完整双后端回放结果。','']
    probe=load(run/'reference/q35-profile/compute-observation-check.json')
    if probe:
        out+=['## 回放工具的独立验证','',f"历史 trace 的一个真实前向投影：计算账 {probe['ledger_ns']['fwd']} ns，Analytical 总量显示 {probe['analytical']['total_display_us']} µs，ns-3 前向计算 {probe['ns3']['phase_report_us']['fwd']} µs。[原始输出及命令](reference/q35-profile/compute-observation-check.json)。这只验证生成/换算/读取链路，不计作本轮冻结输入的 M1 或 M3。",'']
    for name in ('findings.md','reproduce.md'):
        if (run/name).is_file(): out += [(run/name).read_text().strip(),'']
    (run/'comparison.md').write_text('\n'.join(out)+'\n')


if __name__=='__main__':main()
