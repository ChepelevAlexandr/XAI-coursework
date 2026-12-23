"""Таблицы и рисунок курсовой работы из сохранённых решений (без обучения моделей).

Запуск из корня проекта: python3 -B scripts/report_tables.py --out report
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results' / 'alarm'
METHODS = ('fixed adaptive ks_only direction full partial hybrid soft x_only '
           'strict global confidence').split()
USED = ['fixed', 'adaptive', 'ks_only', 'direction', 'soft']
MAIN = ['uniform'] + [k + w for k in ('domain', 'leading', 'uncertain') for w in '248']
SKL = {10003: 'Breast Cancer', 10004: 'Digits'}


def load():
    w = pd.read_csv(RES / 'windows.csv.gz', dtype={'alarm': str})
    for m in USED:
        w[m] = w.alarm.str[METHODS.index(m)] == '1'
    return w


def per_source(x, method):
    """FPR, полнота и BA по каждому набору (разбиения объединяются)."""
    out = {}
    for uid, z in x.groupby('uid'):
        deg = z['drop'] >= .03
        fpr = z.loc[~deg, method].mean()
        tpr = z.loc[deg, method].mean()
        out[uid] = (fpr, tpr, (tpr + 1 - fpr) / 2)
    return pd.DataFrame(out, index=['fpr', 'tpr', 'ba']).T * 100


def num(v, d=2):
    return f'{v:.{d}f}'.replace('.', '{,}').replace('-', '$-$')


def table(path, head, rows, spec):
    body = ' \\\\\n'.join(' & '.join(r) for r in rows)
    path.write_text('\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n'
                    % (spec, ' & '.join(head), body), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='report')
    out = ROOT / ap.parse_args().out
    out.mkdir(exist_ok=True)
    w = load()
    valid = w[w['drop'].notna()]
    main_ = valid[valid.scenario.isin(MAIN)]
    tree = main_[main_.model == 'tree']
    facts = {}
    names = {'fixed': 'Фиксированные пороги', 'ks_only': 'Поправка только на сдвиг входов',
             'direction': 'Поправка только по $H$', 'adaptive': 'Предложенный алгоритм',
             'soft': 'Только прогнозы, без SHAP'}
    for model in ('tree', 'logit'):
        x = main_[main_.model == model]
        src = {m: per_source(x, m) for m in USED}
        rank = pd.read_csv(RES / 'ranking.csv')
        rank = rank[rank.model == model].set_index('method')
        rows = []
        for m, title in names.items():
            f, t, b = src[m].fpr.mean(), src[m].tpr.mean(), src[m].ba.mean()
            rows.append([title, num(f), num(t), num(b), num(rank.loc[m, 'auroc'], 3)])
            facts[f'{model}_{m}'] = [round(f, 2), round(t, 2), round(b, 2)]
        table(out / f'rules_{model}.tex', ['Правило', 'FPR, \\%', 'Полнота, \\%', 'BA, \\%', 'ROC-AUC детектора'],
              rows, 'lrrrr')
        rng = np.random.default_rng(20261223)
        rows = []
        for a, b, title in [('adaptive', 'fixed', 'Алгоритм $-$ фиксированные'),
                            ('adaptive', 'direction', 'Алгоритм $-$ только $H$'),
                            ('adaptive', 'ks_only', 'Алгоритм $-$ только сдвиг'),
                            ('adaptive', 'soft', 'Алгоритм $-$ только прогнозы')]:
            row = [title]
            for col in ('fpr', 'tpr', 'ba'):
                d = (src[a][col] - src[b][col]).dropna().to_numpy()
                boot = d[rng.integers(len(d), size=(10000, len(d)))].mean(1)
                lo, hi = np.quantile(boot, [.025, .975])
                row.append(f'{num(d.mean())} [{num(lo)}; {num(hi)}]')
                facts[f'{model}_{a}-{b}_{col}'] = [round(float(v), 2) for v in (d.mean(), lo, hi)]
            rows.append(row)
        table(out / f'paired_{model}.tex', ['Сравнение', 'FPR, п. п.', 'Полнота, п. п.', 'BA, п. п.'],
              rows, 'lccc')
    # по типам окон
    group = tree.scenario.str.replace('[248]', '', regex=True)
    rows = []
    for g, title in [('uniform', 'Равномерный'), ('domain', 'По первому признаку'),
                     ('leading', 'По ведущему признаку'), ('uncertain', 'Неуверенные прогнозы')]:
        x = tree[group == g]
        row = [title, num(100 * (x['drop'] >= .03).mean(), 1)]
        for m in ('fixed', 'adaptive', 'soft'):
            s = per_source(x, m)
            row.append(f'{num(s.fpr.mean(), 1)} / {num(s.tpr.mean(), 1)}')
            facts[f'{g}_{m}'] = [round(s.fpr.mean(), 1), round(s.tpr.mean(), 1)]
        rows.append(row)
    table(out / 'scenarios.tex', ['Отбор', 'Падения, \\%', 'Фиксированные', 'Адаптивные', 'Только прогнозы'],
          rows, 'lrccc')
    # повреждение признака и замена меток: суммарные числа окон
    rows = []
    for sc, title in [('sensor', 'Перестановка признака'), ('invert', 'Замена меток')]:
        x = valid[(valid.model == 'tree') & (valid.scenario == sc)]
        deg = x['drop'] >= .03
        for m, mt in [('fixed', 'фиксированные'), ('adaptive', 'адаптивные'), ('soft', 'только прогнозы')]:
            tp, fp = int(x.loc[deg, m].sum()), int(x.loc[~deg, m].sum())
            P, N = int(deg.sum()), int((~deg).sum())
            rows.append([title, mt, f'{tp} из {P}', num(100 * tp / P, 1),
                         f'{fp} из {N}' if N else '---', num(100 * fp / N, 1) if N else '---'])
            facts[f'{sc}_{m}'] = [tp, P, fp, N]
    table(out / 'stress.tex', ['Опыт', 'Правило', 'Обнаружено', '\\%', 'Ложные тревоги', '\\%'], rows, 'llrrrr')
    # временные ряды
    x = valid[(valid.model == 'tree') & (valid.scenario == 'time')]
    deg = x['drop'] >= .03
    rows = []
    for m, mt in [('fixed', 'Фиксированные'), ('adaptive', 'Адаптивные'), ('soft', 'Только прогнозы')]:
        rows.append([mt, f'{int(x.loc[deg, m].sum())} из {int(deg.sum())}',
                     f'{int(x.loc[~deg, m].sum())} из {int((~deg).sum())}'])
    table(out / 'time.tex', ['Правило', 'Обнаружено', 'Ложные тревоги'], rows, 'lrr')
    # восемь дополнительных наборов
    t = pd.read_csv(RES / 'old' / 'transfer.csv')
    t = t[(t.view == 'all') & (t.group == 'all') & (t.model == 'tree')].set_index('method')
    rows = []
    for m in ('fixed', 'ks_only', 'direction', 'adaptive', 'soft'):
        r = t.loc[m]
        rows.append([names[m], num(100 * r.fpr), num(100 * r.recall), num(100 * r.ba)])
    table(out / 'extra.tex', ['Правило', 'FPR, \\%', 'Полнота, \\%', 'BA, \\%'], rows, 'lrrr')
    # наборы данных
    cfg = json.loads((ROOT / 'configs' / 'datasets.json').read_text())
    models = json.loads((RES / 'models.json').read_text())
    src = {m: per_source(tree, m) for m in ('fixed', 'adaptive', 'soft')}
    info, errors, labels = [], [], {}
    for uid, x in sorted(tree.groupby('uid')):
        name = SKL.get(uid) or cfg[str(uid)]['name']
        labels[uid] = name
        mm = [m for m in models[str(uid)]['models'] if m['model'] == 'tree']
        deg = x['drop'] >= .03
        ident = 'sklearn' if uid in SKL else str(uid)
        info.append([ident, name, str(mm[0]['p']), str(mm[0]['ref']), num(x.ref_auc.mean(), 3), str(int(deg.sum()))])
        errors.append([name] + [f'{int((x[m] & ~deg).sum())} / {int((~x[m] & deg).sum())}'
                                for m in ('fixed', 'adaptive', 'soft')])
    table(out / 'datasets.tex', ['ID', 'Набор данных', 'Признаки', 'Опорная выборка', 'ROC-AUC', 'Падения'],
          info, 'llrrrr')
    table(out / 'errors.tex', ['Набор данных', 'Фиксированные', 'Адаптивные', 'Только прогнозы'], errors, 'lrrr')
    # рисунок
    plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 10, 'pdf.fonttype': 42})
    order = (src['adaptive'].ba - src['fixed'].ba).dropna().sort_values().index
    fig, ax = plt.subplots(figsize=(6.3, 5.0))
    for i, uid in enumerate(order):
        v = [src[m].ba[uid] for m in ('fixed', 'adaptive', 'soft')]
        ax.plot([min(v), max(v)], [i, i], color='#bbbbbb', lw=1, zorder=1)
    y = range(len(order))
    ax.scatter(src['fixed'].ba[order], y, facecolors='white', edgecolors='black', label='Фиксированные пороги', zorder=2)
    ax.scatter(src['adaptive'].ba[order], y, marker='s', color='#1b3a57', label='Адаптивные пороги', zorder=3)
    ax.scatter(src['soft'].ba[order], y, marker='^', color='#c4561b', label='Только прогнозы', zorder=3)
    ax.set_yticks(list(y), [labels[u] for u in order])
    ax.set_xlabel('Сбалансированная точность, %')
    ax.axvline(50, color='#888888', ls=':', lw=1)
    ax.legend(loc='lower center', bbox_to_anchor=(.4, 1.0), ncol=3, frameon=False, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / 'ba.pdf', metadata={'CreationDate': None})
    facts['soft_beats_adaptive'] = int((src['soft'].ba > src['adaptive'].ba).sum())
    facts['adaptive_beats_fixed'] = int((src['adaptive'].ba > src['fixed'].ba).sum())
    facts['precision'] = {m: round(float(np.mean([z.loc[z[m], 'drop'].ge(.03).mean()
                          for _, z in tree.groupby('uid') if z[m].any()])) * 100, 1)
                          for m in ('fixed', 'adaptive', 'soft')}
    (out / 'facts.json').write_text(json.dumps(facts, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
