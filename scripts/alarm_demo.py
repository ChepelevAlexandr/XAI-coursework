"""Пример для одного окна Digits. Ответы нужны только для обучения."""
import argparse
import numpy as np
from src.alarm_data import SEED,read,split_ids
from src.alarm import Monitor,change,multiplier,SCENARIOS
from scripts.alarm_run import fit_model,plan


def example(scenario,rep):
    uid = 10004
    seed = [SEED,uid,0]
    x,labels,boundary = read(uid)
    train,r,t = split_ids(uid,x,boundary,0)
    ref = x[r]
    explain = fit_model('tree',x[train],labels(train,train),
                        int(np.random.SeedSequence(seed).generate_state(1)[0]))
    pr,phi,_ = explain(ref)
    monitor = Monitor.fit(ref,phi,pr,seed+[1])
    p,q,_ = explain(x[t])
    ids,groups = plan(x[t],p,int(abs(phi).mean(0).argmax()),seed+[2],False)
    block = ids[groups.index((scenario,rep))]
    alarm = monitor.predict(x[t][block],q[block],p[block])
    s,d = change(ref,phi,x[t],q,block[None])
    intensity = np.clip((d[0]-monitor.d0)/monitor.spread,0,1)
    limit = monitor.thresholds*(1+.5*(intensity+intensity.max())*multiplier(alarm['soft_drop']))
    ratio = s[0]/limit
    if not np.isclose(ratio.max(),alarm['score']) or (ratio.max()>1)!=alarm['alarm']:
        raise ArithmeticError('decision mismatch')
    print('Digits, окно',scenario,rep,'из 128 объектов. Модель различает цифры от 0 до 4 и от 5 до 9.')
    for j in np.argsort(-ratio)[:3]:
        print(f'Пиксель {j//8+1},{j%8+1}   изменение SHAP {s[0,j]:.5f}   '
              f'KS {d[0,j]:.3f}   порог {monitor.thresholds[j]:.5f} -> {limit[j]:.5f}')
    print('Тревога при фиксированных порогах', 'да' if alarm['fixed'] else 'нет')
    print('Тревога при адаптивных порогах', 'да' if alarm['alarm'] else 'нет')
    print('Изменение расчётной ROC-AUC (H)',round(alarm['soft_drop'],4))
    print('Фактическое качество проверяется отдельно после получения ответов.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario',choices=SCENARIOS,default='uncertain8')
    parser.add_argument('--rep',type=int,choices=range(100),default=0)
    a = parser.parse_args()
    example(a.scenario,a.rep)
