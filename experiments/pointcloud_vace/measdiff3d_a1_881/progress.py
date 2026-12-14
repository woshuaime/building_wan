#!/usr/bin/env python3
"""Live A1 881 monitor. Reads receipts and nvidia-smi without importing CUDA."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parents[3]
RUN = BASE / 'MeasDiff3D_A1/28d2b21fd874/MeasDiff3D_A1_Server_Package_v1/runs/A1_881'
VIEW = BASE / 'outputs/pointcloud_vace/measdiff3d_a1_881/A1_881_实时进度.txt'
SMI = BASE / 'MeasDiff3D/A_881_eebaf483fdd0/.host/bin/nvidia-smi'
GPU = 'GPU-b6fb252e-60d3-3ee2-db86-c0117a1ab943'
FINAL = {'PAUSED', 'FAILED', 'INCOMPLETE', 'EXTRACTED'}
STAGES = {'verify': '校验', 'environment': '环境检查', 'prepare': '编解码',
          'train_100': '正式训练 · 预览前', 'train_400': '正式训练 · 预览后',
          'archive': '归档及校验'}
for n in (100, 400):
    STAGES.update({f'infer_{n}': f'{n} 步 · Euler 采样',
                   f'recover_{n}_primary': f'{n} 步 · V1+ 几何恢复',
                   f'recover_{n}_native': f'{n} 步 · 原生几何恢复',
                   f'score_{n}': f'{n} 步 · 评价与视频'})


def read(name):
    try:
        return json.loads((RUN / name).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def tail(name, count):
    with (RUN / 'logs' / name).open('rb') as f:
        f.seek(max(0, f.seek(0, 2) - 65536))
        lines = f.read().splitlines()
    rows = []
    for line in lines[-count:]:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def gpu():
    try:
        result = subprocess.check_output(
            [str(SMI) if SMI.exists() else 'nvidia-smi', '-i', GPU,
             '--query-gpu=utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits'], text=True, timeout=2, stderr=subprocess.DEVNULL)
        util, used, total = map(int, result.split(','))
        return f'GPU 计算 {util:3d}%    整卡显存 {used / 1024:4.1f} / {total / 1024:.1f} GiB  ({used / total:.0%})'
    except (OSError, subprocess.SubprocessError, ValueError):
        return 'GPU 读数暂不可用'


def bar(current, total, width):
    filled = min(width, current * width // total)
    return '█' * filled + '░' * (width - filled) + f'  {current:3d}/{total}  {current/total:5.1%}'


def render(width=36):
    s = read('STATUS.json')
    p = read('status/progress.json')
    stage, state = s.get('stage', ''), s.get('state', '等待状态')
    step, total = p.get('step', 0), p.get('goal', 400)
    stamp = datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%H:%M:%S')
    if state == 'RUNNING' and not Path(f"/proc/{s['runner_pid']}").exists():
        state = '控制器已退出，请检查日志'
    out = [f'  MeasDiff3D  A1  /  881        {stamp} JST     {state}', '',
           f'  训练  {bar(step, total, width)}', '']
    if stage.startswith('infer_'):
        snap = int(stage.split('_')[1])
        ticks = [r['iteration'] for r in tail('sampler.jsonl', 16) if r.get('train_step') == snap]
        out += [f'  采样  {bar(ticks[-1] if ticks else 0, 16, width)}', '']
    if state in FINAL:
        out.append('  ' + {'EXTRACTED': '已提面，完整性待复核', 'INCOMPLETE': '已归档，主分支提面或实测约束不完整',
                            'FAILED': '执行失败', 'PAUSED': '已安全暂停'}[state])
    else:
        out.append('  当前    ' + STAGES.get(stage, stage))
    if s.get('reason'):
        out.append('  原因    ' + s['reason'])
    if state == 'RUNNING' and stage.startswith('train_') and step:
        rows = [x for x in tail('train.jsonl', 21)
                if x.get('event') == 'update' and (stage == 'train_100' or x['step'] > 100)]
        if len(rows) >= 3 and rows[-1]['step'] > rows[0]['step']:
            start, end = [datetime.strptime(r['time'], '%Y-%m-%dT%H:%M:%S%z') for r in (rows[0], rows[-1])]
            dt = (end-start).total_seconds() / (rows[-1]['step'] - rows[0]['step'])
            remaining = max(0, round(dt * (total - step)))
            out.append(f'  步速    {dt:.2f} 秒/步    训练约余 {remaining//60:02d}分{remaining%60:02d}秒 · 不含推理与导出')
    if p:
        out += [f"  损失    {p['loss']:.5f}     梯度范数 {p['grad_norm']:.5f}     用时 {p['seconds']:.2f} 秒",
                f"  保存    {read('checkpoints/latest.json').get('step', 0)}/{total} 步     每 25 步保存一次"]
    out += ['', '  A6000   ' + gpu()]
    if p:
        out.append(f"  本段    显存峰值 {p['peak_allocated_MiB']/1024:.2f} GiB    预留 {p['peak_reserved_MiB']/1024:.2f} GiB")
    out += ['', '  100 步预览  ' + ('已完成' if read('status/score_100.json') else '待完成') +
            '     400 步评价  ' + ('已完成' if read('status/score_400.json') else '待完成')]
    if state in ('INCOMPLETE', 'EXTRACTED'):
        out.append('  已打包  RETURN_A1_881.zip    详见 REPORT.md')
    elif state == 'RUNNING':
        out.append('  只读监视 · 每 2 秒刷新 · 关闭面板不影响训练')
    return '\n'.join(out) + '\n', state != 'RUNNING' and bool(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--editor', action='store_true', help='publish the VS Code text view')
    ap.add_argument('--once', action='store_true')
    args = ap.parse_args()
    if args.editor:
        VIEW.parent.mkdir(parents=True, exist_ok=True)
    try:
        while True:
            width = 36 if args.editor else max(12, min(44, shutil.get_terminal_size().columns - 32))
            text, stop = render(width)
            if args.editor:
                tmp = VIEW.with_suffix('.tmp')
                tmp.write_text(text, encoding='utf-8')
                tmp.replace(VIEW)
            else:
                if sys.stdout.isatty() and not args.once:
                    print('\033[H\033[2J', end='')
                print(text, end='', flush=True)
            if args.once or stop:
                break
            time.sleep(2)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
