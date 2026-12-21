"""Пересчёт основных показателей средствами стандартной библиотеки Python."""

import csv
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import gzip
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / 'results' / 'alarm'
SOURCES = (1, 107, 110, 146, 148, 149, 165, 176, 186, 242, 267, 285,
           291, 294, 464, 545, 602, 850, 10003, 10004)
MODELS = ('tree', 'logit')
MAIN = {'uniform', 'domain2', 'domain4', 'domain8', 'leading2', 'leading4',
        'leading8', 'uncertain2', 'uncertain4', 'uncertain8'}
DROP = Decimal('0.03')


def recount(stream):
    """Count TP, FP, TN, FN for each arm on exactly the same eligible windows."""
    result = {(m, u): (Counter(), Counter()) for m in MODELS for u in SOURCES}
    seen = set()
    for r in csv.DictReader(stream):
        scenario = r['scenario']
        if scenario in ('sensor', 'invert', 'time'):
            continue
        model, uid, split, rep = r['model'], int(r['uid']), int(r['split']), int(r['rep'])
        key = model, uid, split, scenario, rep
        if ((model, uid) not in result or scenario not in MAIN
                or split not in range(3) or rep not in range(100) or key in seen):
            raise ValueError(f'Неожиданное или повторное окно {key}')
        seen.add(key)
        bits = r['alarm']
        if len(bits) < 2 or set(bits) - {'0', '1'}:
            raise ValueError(f'Некорректный сигнал {key}')
        # AUC is undefined on a one-class window. It cannot count as a negative.
        if r['drop'] == '':
            for counts in result[model, uid]:
                counts['NA'] += 1
            continue
        drop = Decimal(r['drop'])
        if not drop.is_finite() or not -1 <= drop <= 1:
            raise ValueError(f'Некорректное падение ROC-AUC {key}')
        for counts, bit in zip(result[model, uid], bits[:2]):
            if drop >= DROP:
                counts['TP' if bit == '1' else 'FN'] += 1
            else:
                counts['FP' if bit == '1' else 'TN'] += 1
    expected = len(result) * 3 * len(MAIN) * 100
    if len(seen) != expected:
        raise ValueError(f'Есть {len(seen)} из {expected} основных окон')
    return result


def rates(counts):
    positive = counts['TP'] + counts['FN']
    negative = counts['TN'] + counts['FP']
    fpr = Fraction(counts['FP'], negative) if negative else None
    if not positive or not negative:
        return fpr, None, None
    recall = Fraction(counts['TP'], positive)
    return fpr, recall, (1 + recall - fpr) / 2


def show(result, model):
    print('\n' + ('Бустинг, основная проверка' if model == 'tree' else
                   'Логистическая регрессия, проверка переноса'))
    print('Пары чисел в порядке fixed / adaptive. Разности в п. п., adaptive минус fixed.')
    print('     ID            FP            FN      ΔFPR   ΔRecall       ΔBA      NA')
    effects = {k: {} for k in ('FPR', 'Recall', 'BA')}
    totals = [Counter(), Counter()]
    for uid in SOURCES:
        left, right = result[model, uid]
        totals[0].update(left)
        totals[1].update(right)
        out = f"{uid:7} {left['FP']:6}/{right['FP']:<6} {left['FN']:6}/{right['FN']:<6}"
        for name, a, b in zip(effects, rates(left), rates(right)):
            if a is None:
                out += f"{'NA':>10}"
            else:
                effects[name][uid] = a, b
                out += f'{float(100*(b-a)):+10.3f}'
        print(out + f"{left['NA']:8}")
    for method, counts in zip(('fixed', 'adaptive'), totals):
        print(method, ' '.join(f'{k}={counts[k]}' for k in ('TP', 'FP', 'TN', 'FN', 'NA')))
    print('Средние с равным весом источников. Число пригодных наборов указано отдельно.')
    for name, pairs in effects.items():
        if not pairs:
            print(name, 'нет пригодных источников')
            continue
        a, b = map(mean, zip(*pairs.values()))
        print(f'{name:6s}  n={len(pairs):2d}  {float(a):.4%} -> {float(b):.4%}  '
              f'Δ {float(100*(b-a)):+.4f} п. п.')
        if len(pairs) > 1:
            # Remove each of the 20 sources once, including those ineligible here.
            loo = [mean(y-x for uid, (x, y) in pairs.items() if uid != omit) for omit in SOURCES]
            same = all((val > 0) - (val < 0) == (b > a) - (b < a) for val in loo)
            print(f'  Исключение одного набора даёт Δ от {float(100*min(loo)):+.4f} '
                  f'до {float(100*max(loo)):+.4f} п. п., '
                  + ('знак сохраняется' if same else 'знак может измениться'))


if __name__ == '__main__':
    with gzip.open(ROOT / 'windows.csv.gz', 'rt', encoding='utf-8', newline='') as fp:
        data = recount(fp)
    print('Наблюдаемое падение ROC-AUC ≥ 0,03. NA означает, что ROC-AUC не определена.')
    for kind in MODELS:
        show(data, kind)
    print('\nЭто пересчёт точечных оценок. Для проверки гипотезы нужны также интервалы.')
