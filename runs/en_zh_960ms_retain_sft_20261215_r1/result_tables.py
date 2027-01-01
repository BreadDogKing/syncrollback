"""Aggregate-only report tables for the retained model development comparison."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
auto = json.loads((root/'matrix_summary.json').read_text())
results = json.loads((root/'paired_matrix.json').read_text())
names = {'zero': '零留尾', 'c2': 'C2', 'fixed': 'Fixed', 'repeat': '重复输入', 'mfa': 'MFA',
         'fixed_mfa': 'Fixed@MFA', 'tight': 'C2 0.99', 'fixed_tight': 'Fixed 0.99'}
groups = {'natural': '自然', 'hard': '困难'}
models = {'old': '原', 'new': '新'}


def interval(r, metric):
    scale = 1 if metric == 'xl' else 100
    decimals = 5 if metric == 'xl' else 2
    lo, hi = r['ci']
    return (f"{scale*r['delta']:+.{decimals}f} "
            f"[{scale*lo:+.{decimals}f}, {scale*hi:+.{decimals}f}]")


def write(out):
    def line(s=''):
        print(s, file=out)

    line('# 英中 960 ms 留尾感知训练对照表')
    line()
    line('两组各 30 句，均为开发诊断。原、新分别表示原短窗和留尾感知训练的第 500 步。'
         '先看[分析与限制](RESULTS.md)。所有策略在句级质量、逐词和计算耗时表中保留空译。'
         '延迟只看两套底座所有策略共同非空的句子。时间单位为毫秒。')
    for group, title in groups.items():
        record = results[group]
        entries = [(base, arm, auto[f'{group}_{base}_{arm}'], record['stats'][base+'_'+arm])
                   for base in models for arm in names if base+'_'+arm in record['stats']]
        line()
        line(f'## {title}组')
        line()
        line(f"严格切点的可判源词数为 {record['n']}，另有 {record['unknown']} 个未知。"
             '完整覆盖以严格切点为单位。旧帧为第 2 轮至末轮实收总数。'
             '补回指首次正确晚于观察轮且句末仍正确。漏译含独立指称丢失。首错、双译和冲突按目标词统计。')
        line()
        line('|底座|策略|旧帧|完整覆盖|按时|句末|补回|漏译|首错|双译|冲突|立即 EOS 轮|最长连续空停|')
        line('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for b,a,s,d in entries:
            counts = '|'.join(str(d[k]) for k in ('timely','final','rescued','miss','wrong','double',
                                                   'conflict','waits','streak'))
            line(f"|{models[b]}|{names[a]}|{s['total']}|{s['coverage']['strict'].get('full',0)}|{counts}|")
        line()
        line(f"共同非空 {entries[0][2]['shared']['n']} 句。长度比为非空白字符总数之比，P95 为单轮计算耗时，积压为最大等待时长。")
        line()
        line('|底座|策略|BLEU|chrF|XCOMET-XL|长度比|空译|CU-LAAL|CA-LAAL|RTF|P95|积压|')
        line('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for b,a,s,d in entries:
            t = s['shared']
            line(f"|{models[b]}|{names[a]}|{s['bleu']:.2f}|{s['chrf']:.2f}|{s['xl']:.5f}|"
                 f"{s['ratio']:.3f}|{s['empty']}|{t['cu_laal']:.1f}|{t['ca_laal']:.1f}|"
                 f"{s['rtf']:.2f}|{s['p95']:.0f}|{s['peak_ms']:.0f}|")
        line()
        line('每行按前者减后者计算。胜负为目标词胜数和负数，交互项为新底座的策略差减去原底座的策略差。'
             '按时与句末的差值使用百分点，XCOMET-XL 用原始分。方括号内为按 talk 配对重采样的 95% 区间。')
        line()
        line('|比较|底座|按时胜/负|按时差|句末胜/负|句末差|XCOMET-XL 差|')
        line('|---|---|---:|---|---:|---|---|')
        for name, pairs in record['pairs'].items():
            label = ' − '.join(names[k] for k in name.split('-'))
            if group == 'natural' and name == 'mfa-fixed':
                label += '（预算有差）'
            for kind, metrics in pairs.items():
                values = []
                for m in ('timely','final','xl'):
                    r = metrics[m]['full']
                    if m != 'xl':
                        values.append(f"{r['wins']}/{r['losses']}" if 'wins' in r else '—')
                    values.append(interval(r,m))
                kind_label = {**models,'change':'新 − 原','interaction':'交互'}[kind]
                line('|'+label+'|'+kind_label+'|'+'|'.join(values)+'|')
        line()
        line('### 逐场方向与单句敏感性')
        line()
        line('胜/平/负按每场的词数净差判断。自然组去掉原先连续空停八轮的长句，困难组去掉出现整句空译的句子。'
             '去句仅用于敏感性分析。')
        line()
        line('|比较|按时场次|句末场次|去句后按时净词数|去句后句末净词数|去句后 XCOMET-XL 差|')
        line('|---|---:|---:|---:|---:|---:|')
        for name, pairs in record['pairs'].items():
            if name not in ('c2','c2-zero','c2-fixed','c2-repeat','tight-fixed_tight','mfa-fixed_mfa'):
                continue
            key = 'change' if name == 'c2' else 'new'
            values = pairs[key]
            label = 'C2 新 − 原' if name == 'c2' else '新 ' + ' − '.join(names[k] for k in name.split('-'))
            a,b = values['timely'],values['final']
            def talks(r):
                return '/'.join(map(str,r['full']['talks']))
            line(f"|{label}|{talks(a)}|{talks(b)}|{a['omit']['net']:+.0f}/{a['omit']['n']}|"
                 f"{b['omit']['net']:+.0f}/{b['omit']['n']}|{values['xl']['omit']['delta']:+.5f}|")


if __name__ == '__main__':
    with (root/'RESULT_TABLES.md').open('x') as output:
        write(output)
