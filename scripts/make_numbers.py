"""Collect every number quoted in the report and the disclosure into report/numbers.tex.

Nothing in the LaTeX sources is typed by hand: each quoted figure is a macro defined here from
results/*.json and runs/*/train_log.json.   python scripts/make_numbers.py
"""
import json
import os

from common import RESULTS, ROOT, RUNS

OUT = os.path.join(ROOT, 'report', 'numbers.tex')
NA = 'n/a'


def jload(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def pct(x, nd=1):
    return NA if x is None else f'{100 * x:.{nd}f}\\,\\%'


def num(x, nd=2):
    return NA if x is None else f'{x:.{nd}f}'


def sci(x):
    if x is None:
        return NA
    if x == 0:
        return '0'
    e = int(f'{x:e}'.split('e')[1])
    mant = x / 10 ** e
    if -2 <= e <= 2:
        return f'{x:.3g}'
    return f'${mant:.1f}\\times10^{{{e}}}$'


def big(x):
    if x is None:
        return NA
    return f'{x:,}'.replace(',', '\\,')


def times(x):
    if x is None:
        return NA
    return f'{x:.0f}' if x >= 100 else (f'{x:.1f}' if x >= 10 else f'{x:.2f}')


def main():
    M = {}
    # ---------------------------------------------------------------- training
    for run, tag in [('mnist_T0', 'MnistTzero'), ('mnist_T1', 'MnistTone'), ('mnist_T2', 'MnistTtwo'),
                     ('fashion_T0', 'FashionTzero'), ('fashion_T1', 'FashionTone'), ('fashion_T2', 'FashionTtwo')]:
        p = os.path.join(RUNS, run, 'train_log.json')
        lg = json.load(open(p)) if os.path.exists(p) else None
        M['Acc' + tag] = pct(lg['test_acc'], 2) if lg else NA
        if lg:
            import math
            last = lg['steps'][-5:]
            reg = sum(r['reg'] for r in last) / len(last)
            M['CoarseCert' + tag] = sci(0.01 * (math.exp(reg) - 1))
            if 'coh' in last[-1]:
                M['Coh' + tag] = num(sum(r['coh'] for r in last) / len(last), 3)
            M['TrainMin' + tag] = f"{lg['train_time_s'] / 60:.0f}"
        else:
            M['CoarseCert' + tag] = M['TrainMin' + tag] = NA
        if lg:
            M['Params'] = big(lg['params'])

    abl = jload('attention_ablation.json')
    if abl:
        for run, tag in [('mnist_T0', 'MnistTzero'), ('mnist_T1', 'MnistTone'), ('mnist_T2', 'MnistTtwo'),
                         ('fashion_T0', 'FashionTzero'), ('fashion_T1', 'FashionTone'), ('fashion_T2', 'FashionTtwo')]:
            if run in abl:
                M['AblExact' + tag] = pct(abl[run]['acc_exact'], 1)
                M['AblUniform' + tag] = pct(abl[run]['acc_uniform'], 1)
                M['AblZero' + tag] = pct(abl[run]['acc_zero'], 1)
                M['Ent' + tag] = num(abl[run]['entropy_over_max_median'], 3)
                M['CohTest' + tag] = num(abl[run].get('coherence_final_layer'), 2)

    # ---------------------------------------------------------------- synthetic (notebook 01)
    syn = jload('synthetic_tightness.json')
    if syn:
        t = syn['table']
        i = syn['bins'].index('2-4')
        j = syn['bins'].index('1-2')
        M['SynTightM'] = num(t['AERA-M (sandwich)'][i], 2)
        M['SynTightMlow'] = num(t['AERA-M (sandwich)'][j], 2)
        M['SynTightTaylor'] = big(round(t['Taylor-2 + Lagrange remainder'][i]))
        M['SynTightTaylorLow'] = big(round(t['Taylor-2 + Lagrange remainder'][j]))
        M['SynTightZero'] = big(round(t['zero-order + e^eta/2 bound'][i]))
        M['SynBlocks'] = big(sum(t['blocks']))
    fam = jload('synthetic_families.json')
    if fam:
        def famv(kind, tr, mode='AERA-M'):
            for r in fam:
                if r['keys'] == kind and abs(r['tau_rel'] - tr) < 1e-12 and r['mode'] == mode:
                    return r['refined_frac']
        M['SynFamClust'] = pct(famv('clustered', 0.01))
        M['SynFamSmooth'] = pct(famv('smooth', 0.01))
        M['SynFamGauss'] = pct(famv('gaussian', 0.01))
        total_syn_v = sum(r['violations'] for r in fam)
    else:
        total_syn_v = 0

    # ---------------------------------------------------------------- E1 / E2
    total_q, total_v, max_ratio = 0, total_syn_v if fam else 0, 0.0
    e1 = {}
    for run in ('mnist_T0', 'mnist_T1', 'mnist_T2', 'fashion_T0', 'fashion_T1', 'fashion_T2'):
        r = jload(f'attention_{run}.json')
        if not r:
            continue
        e1[run] = r
        for row in r['e1']:
            total_q += row['queries']; total_v += row['violations']; max_ratio = max(max_ratio, row['max_err_over_tau'])

    def e1v(run, layer, tau, mode='M', style='sandwich', m=64, rank='None', field='refined_frac'):
        if run not in e1:
            return None
        for row in e1[run]['e1']:
            if (row['layer'] == layer and abs(row['tau_rel'] - tau) < 1e-12 and row['mode'] == mode and row['cert_style'] == style
                    and row['m'] == m and row['rank'] == rank):
                return row[field]

    for run, tag in [('mnist_T0', 'Tzero'), ('mnist_T1', 'Tone'), ('mnist_T2', 'Ttwo'),
                     ('fashion_T0', 'FTzero'), ('fashion_T1', 'FTone'), ('fashion_T2', 'FTtwo')]:
        for tau, tt in [(0.1, 'Hi'), (0.03, 'Mid'), (0.01, 'Lo'), (0.003, 'VLo')]:
            M[f'{tag}Ref{tt}'] = pct(e1v(run, 1, tau))
            M[f'{tag}RefLayerOne{tt}'] = pct(e1v(run, 0, tau))
            M[f'{tag}Mac{tt}'] = pct(e1v(run, 1, tau, field='mac_ratio'))
            M[f'{tag}MacRankFour{tt}'] = pct(e1v(run, 1, tau, rank='4', field='mac_ratio'))
            M[f'{tag}RefRankFour{tt}'] = pct(e1v(run, 1, tau, rank='4'))
            M[f'{tag}RefT{tt}'] = pct(e1v(run, 1, tau, mode='T'))
            M[f'{tag}RefTaylor{tt}'] = pct(e1v(run, 1, tau, mode='T', style='taylor'))
            M[f'{tag}Coarse{tt}'] = pct(e1v(run, 1, tau, field='coarse_only_frac'))
        M[f'{tag}Spearman'] = num(e1v(run, 1, 0.03, field='spearman'), 2)
        M[f'{tag}TightM'] = num(e1v(run, 1, 0.03, field='tight_median'), 1)
        M[f'{tag}TightT'] = num(e1v(run, 1, 0.03, mode='T', field='tight_median'), 1)
    M['TotalQueries'] = big(total_q)
    M['TotalQueriesM'] = f'{total_q / 1e6:.1f}' if total_q else NA
    M['MaxErrOverTau'] = num(max_ratio, 3)

    def e2v(run, R, meth, field, m=64):
        if run not in e1:
            return None
        for row in e1[run]['e2']:
            if row['m'] == m and row['R'] == R and row['method'] == meth:
                return row.get(field)

    for run, tag in [('mnist_T0', ''), ('fashion_T0', 'F'), ('mnist_T2', 'Ttwo'), ('fashion_T2', 'FTtwo')]:
        for R, rt in [(1, 'One'), (2, ''), (4, 'Four')]:
            for meth, mt in [('topk_drop', 'Topk'), ('zero_order', 'Zero'), ('aeraT', 'AeraT'), ('aeraM', 'AeraM'),
                             ('aeraT_questsel', 'AeraTq')]:
                M[f'{tag}EBerr{mt}{rt}'] = sci(e2v(run, R, meth, 'err_median'))
                M[f'{tag}EBflip{mt}{rt}'] = pct(e2v(run, R, meth, 'flip_rate'), 2)
        M[f'{tag}EBflipZeroR'] = pct(e2v(run, 0, 'zero_order', 'flip_rate'), 2)
        M[f'{tag}EBflipAeraZeroR'] = pct(e2v(run, 0, 'aeraT', 'flip_rate'), 2)
        M[f'{tag}EBerrAeraTZeroR'] = sci(e2v(run, 0, 'aeraT', 'err_median'))
        M[f'{tag}EBerrZeroZeroR'] = sci(e2v(run, 0, 'zero_order', 'err_median'))
        M[f'{tag}FlipImages'] = big(e1[run]['flip_images']) if run in e1 else NA
    M['EBflipAera'] = M.get('EBflipAeraT', NA)

    # ---------------------------------------------------------------- E3 / E4
    sound_fail, dec_imgs, dec_ratio, dec_cert_min, dec_disagree = 0, 0, 0.0, 1.0, 0
    for run, tag in [('mnist_T0', ''), ('mnist_T1', 'Tone'), ('fashion_T0', 'F'), ('fashion_T1', 'FTone'),
                     ('mnist_T2', 'Ttwo'), ('fashion_T2', 'FTtwo')]:
        r = jload(f'decision_{run}.json')
        if not r:
            continue

        def e3v(policy, field, m=64, rank='None', mode='T'):
            for row in r['e3']:
                if row['policy'] == policy and row['m'] == m and row['rank'] == rank and row['mode'] == mode:
                    return row[field]
        for row in r['e3']:
            sound_fail += int(not row['all_sound']); dec_imgs += row['images']
            dec_ratio = max(dec_ratio, row['max_err_over_bound'])
            dec_cert_min = min(dec_cert_min, row['certified'])
            dec_disagree += round((1 - row['agreement']) * row['images'])
        M[f'{tag}DecImages'] = big(e3v('global', 'images'))
        M[f'{tag}DecCertCoarse'] = pct(e3v('global', 'coarse_certified'))
        M[f'{tag}DecCert'] = pct(e3v('global', 'certified'))
        M[f'{tag}DecRefGlobal'] = pct(e3v('global', 'refined_frac_mean'))
        M[f'{tag}DecRefGlobalMed'] = pct(e3v('global', 'refined_frac_median'))
        M[f'{tag}DecRefGlobalPninety'] = pct(e3v('global', 'refined_frac_p90'))
        M[f'{tag}DecRefUniform'] = pct(e3v('uniform', 'refined_frac_mean'))
        M[f'{tag}DecMacGlobal'] = pct(e3v('global', 'mac_ratio_mean'))
        M[f'{tag}DecMacUniform'] = pct(e3v('uniform', 'mac_ratio_mean'))
        M[f'{tag}DecAgree'] = pct(e3v('global', 'agreement'))
        M[f'{tag}DecIters'] = num(e3v('global', 'iters_mean'), 2)
        M[f'{tag}DecRefRankFour'] = pct(e3v('global', 'refined_frac_mean', rank='4'))
        M[f'{tag}DecMacRankFour'] = pct(e3v('global', 'mac_ratio_mean', rank='4'))
        M[f'{tag}DecRefM'] = pct(e3v('global', 'refined_frac_mean', mode='M'))
        M[f'{tag}DecRefSixteen'] = pct(e3v('global', 'refined_frac_mean', m=16))
        for row in r['e4']:
            tt = {0.1: 'Hi', 0.03: 'Mid', 0.01: 'Lo'}[row['tau_rel']]
            M[f'{tag}AllAgree{tt}'] = pct(row['agreement'], 1)
            M[f'{tag}AllRefOne{tt}'] = pct(row['refined_frac_per_layer'][0])
            M[f'{tag}AllRefTwo{tt}'] = pct(row['refined_frac_per_layer'][1])
            total_v += int(row['violations'])
    M['DecSoundFail'] = str(sound_fail)
    M['DecCertMin'] = pct(dec_cert_min)
    M['DecDisagree'] = str(dec_disagree)
    if dec_cert_min < 1 or dec_disagree or sound_fail:
        print('WARNING: a decision row is not fully certified/agreeing/sound', dec_cert_min, dec_disagree, sound_fail)
    M['DecImagesTotal'] = big(dec_imgs)
    M['DecMaxRatio'] = num(dec_ratio, 2)

    # ---------------------------------------------------------------- decode
    dec = jload('decode_threads1.json')
    if dec:
        rows = dec['rows']
        nmax = max(r['n'] for r in rows)
        M['DecNmax'] = big(nmax)

        def dv(kind, n, tau, field):
            for r in rows:
                if r['kind'] == kind and r['n'] == n and abs(r['tau_rel'] - tau) < 1e-12:
                    return r.get(field)
        for kind, kt in [('clustered', 'Clust'), ('smooth', 'Smooth'), ('gaussian', 'Gauss')]:
            M[f'DecSpeed{kt}'] = times(dv(kind, nmax, 0.01, 'speedup'))
            M[f'DecSpeed{kt}Loose'] = times(dv(kind, nmax, 0.05, 'speedup'))
            M[f'DecBytes{kt}'] = pct(dv(kind, nmax, 0.01, 'bytes_read_frac'))
            M[f'DecRef{kt}'] = pct(dv(kind, nmax, 0.01, 'refined_frac'))
            M[f'DecBytes{kt}Loose'] = pct(dv(kind, nmax, 0.05, 'bytes_read_frac'))
            M[f'DecRef{kt}Loose'] = pct(dv(kind, nmax, 0.05, 'refined_frac'))
            M[f'DecAeraMs{kt}Loose'] = num(dv(kind, nmax, 0.05, 'aera_ms'), 2)
            M[f'DecExactMs{kt}'] = num(dv(kind, nmax, 0.01, 'exact_ms'), 2)
            M[f'DecAeraMs{kt}'] = num(dv(kind, nmax, 0.01, 'aera_ms'), 2)
            M[f'DecSpeed{kt}Small'] = times(dv(kind, min(r['n'] for r in rows), 0.01, 'speedup'))
        M['DecViolations'] = str(sum(r['violations'] for r in rows))
        M['DecQueries'] = big(sum(r['queries'] for r in rows))
        total_v += sum(r['violations'] for r in rows)
        M['DecSummaryFrac'] = pct(rows[0]['summary_bytes'] / rows[0]['kv_bytes'])
        M['DecNmin'] = big(min(r['n'] for r in rows))
        M['DecBuildS'] = num(max(r['build_s'] for r in rows), 1)
    # ---------------------------------------------------------------- LLM (Qwen2.5-0.5B)
    llm_q, llm_v = 0, 0
    for mm, mt in ((64, ''), (16, 'Sixteen')):
        r = jload(f'llm_qwen_m{mm}.json')
        if not r:
            continue
        tol = [x for x in r['summary'] if x['kind'] == 'tolerance']
        llm_q += sum(x['queries'] for x in tol); llm_v += sum(x['violations'] for x in tol)
        M[f'LlmRefMin{mt}'] = pct(min(x['refined_frac'] for x in tol), 1)
        M[f'LlmMacMin{mt}'] = pct(min(x['mac_ratio'] for x in tol), 0)

        def lt(layout, rank, mode, tr, field='refined_frac'):
            for x in tol:
                if x['layout'] == layout and x['rank'] == rank and x['mode'] == mode and abs(x['tau_rel'] - tr) < 1e-12:
                    return x[field]
        M[f'LlmRefContig{mt}'] = pct(lt('contiguous', 8, 'M', 0.1), 1)
        M[f'LlmRefTree{mt}'] = pct(lt('pca_tree', 8, 'M', 0.1), 1)
        for x in r['summary']:
            if x['kind'] == 'spread':
                tag = 'Contig' if x['layout'] == 'contiguous' else 'Tree'
                M[f'LlmSpread{tag}{mt}'] = num(x['true_range_median'], 1)
                M[f'LlmSpreadW{tag}{mt}'] = num(x['true_range_mass_weighted_median'], 1)
                M[f'LlmBoundRatio{tag}{mt}'] = num(x['bound_over_true_median'], 1)
                M[f'LlmTopMass{tag}{mt}'] = pct(x['top_block_mass_median'], 0)
            if x['kind'] == 'equal_budget':
                tag = 'Contig' if x['layout'] == 'contiguous' else 'Tree'
                meth = {'topk_drop': 'Topk', 'zero_order': 'Zero', 'aeraT': 'AeraT'}[x['method']]
                M[f'LlmEB{meth}{tag}{mt}'] = num(x['err_geomean'], 3)
        M['LlmHeads'] = str(r['heads'] * r['layers'])
        M['LlmCtx'] = big(r['ctx'])
    M['LlmQueries'] = big(llm_q)
    M['LlmViolations'] = str(llm_v)
    total_v += llm_v
    sp = jload('spread_comparison.json')
    if sp:
        for key, tag in (('CertViT mnist_T0, final layer, m=64', 'MnistTzero'), ('CertViT mnist_T1, final layer, m=64', 'MnistTone'),
                         ('CertViT mnist_T2, final layer, m=64', 'MnistTtwo'), ('CertViT fashion_T2, final layer, m=64', 'FashionTtwo'),
                         ('CertViT fashion_T0, final layer, m=64', 'FashionTzero'), ('CertViT fashion_T1, final layer, m=64', 'FashionTone'),
                         ('synthetic clustered keys, m=64', 'Clustered')):
            if key in sp:
                M[f'SpreadW{tag}'] = num(sp[key]['true_range_mass_weighted_median'], 2)
                M[f'BoundRatio{tag}'] = num(sp[key]['bound_over_true_median'], 1)
                M[f'TopMass{tag}'] = num(sp[key]['top_block_mass_median'], 2)
    pb = jload('llm_qwen_bounds.json')
    if pb:
        for x in pb['rows']:
            total_v += x['violations']
            tag = {'summary': 'Summ', 'summary+outliers': 'SummOut', 'oracle_eta': 'Oracle', 'oracle_eta+outliers': 'OracleOut'}[x['variant']]
            mt = '' if x['m'] == 64 else 'Sixteen'
            tt = {0.1: 'Hi', 0.03: 'Mid'}[x['tau_rel']]
            M[f'LlmProbe{tag}{mt}{tt}'] = pct(x['refined_frac'], 1)
    M['TotalViolations'] = str(total_v)

    # any result macro referenced in the LaTeX sources but not produced yet -> n/a (drafts always compile)
    import glob
    import re
    prefixes = ('Dec', 'Llm', 'Acc', 'EB', 'FEB', 'Tzero', 'Tone', 'FTzero', 'FTone', 'Syn', 'Total', 'Spread',
                'Bound', 'CoarseCert', 'Train', 'Params', 'Max', 'All', 'Flip', 'FFlip', 'FDec', 'ToneDec', 'FToneDec', 'Ttwo', 'FTtwo', 'Coh',
                'Abl', 'Ent', 'TopMass')
    for tex in glob.glob(os.path.join(ROOT, 'report', '*.tex')) + glob.glob(os.path.join(ROOT, 'patent', '*.tex')):
        if tex.endswith('numbers.tex'):
            continue
        for name in re.findall(r'\\([A-Za-z]+)', open(tex).read()):
            if name.startswith(prefixes) and name not in M:
                M[name] = NA
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        f.write('% auto-generated by scripts/make_numbers.py; do not edit\n')
        for k in sorted(M):
            assert k.isalpha(), k
            f.write(f'\\newcommand{{\\{k}}}{{{M[k]}\\xspace}}\n')
    print(f'wrote {len(M)} macros to {OUT}')
    missing = [k for k, v in M.items() if v == NA]
    if missing:
        print('missing:', ' '.join(sorted(missing)))


if __name__ == '__main__':
    main()
