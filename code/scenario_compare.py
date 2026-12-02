"""Сравнение атаки и обороны при изменении одного входа за раз."""

import json

import numpy as np
import pandas as pd

from study import DATA, FEATURES, OUT, SEEDS, fit_network, predict

STEP = 0.20
MIN_NEIGHBOURS = 20

def comparable_rows(point, varied, train_x, sigma):
    # Для изменённого входа беру допуск 0,10. Остальные проверяю по их разбросу.
    widths = sigma[:3].copy()
    if varied < 3:
        widths[varied] = 0.10
    return int(((np.abs(train_x[:, :3] - point[:3]) <= widths).all(axis=1)
                & (train_x[:, 3] == point[3])).sum())

def forecast(points, models, mu, sigma):
    return np.array([predict((points-mu)/sigma, model) for model in models])

def main():
    dataset = pd.read_csv(DATA/'dataset.csv')
    train = dataset[dataset.season <= 2023]
    test = dataset[dataset.season == 2025].copy()
    x = train[FEATURES].to_numpy()
    mu, sigma = x.mean(axis=0), x.std(axis=0)
    old = json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    best = old['best']
    models = [fit_network((x-mu)/sigma, train.points.to_numpy()/3,
                          best['width'], seed, best['l2'])[0] for seed in SEEDS]
    anchors = test[FEATURES].to_numpy()
    reference = forecast(anchors, models, mu, sigma)
    saved = pd.read_csv(OUT/'test_predictions.csv')
    assert np.allclose(reference.mean(axis=0), saved.prediction_nn, atol=1e-10)
    effects = []
    trajectories = []
    cases = {('Arsenal','Bournemouth'), ('Everton','Liverpool')}
    raw_linear = np.linalg.lstsq(np.c_[np.ones(len(x)),x],train.points.to_numpy(),rcond=None)[0]
    for i, row in enumerate(test.itertuples(index=False)):
        a = anchors[i]
        record = {'date':row.date,'fixture_id':row.fixture_id,'club':row.club,
                  'opponent':row.opponent,'home':row.home,'base':reference[:,i].mean()}
        # Каждый сценарий начинаю с исходных данных матча.
        for j, sign in enumerate((1,-1,-1,1)):
            original, changed = a.copy(), a.copy()
            if j < 3:
                changed[j] = a[j] + sign*STEP
            else:
                original[3], changed[3] = 0, 1
            q = forecast(np.array([original,changed]),models,mu,sigma)
            dx = q[:,1]-q[:,0]
            key = FEATURES[j]
            n0, n1 = [comparable_rows(point,j,x,sigma) for point in (original,changed)]
            record.update({f'{key}_delta':dx.mean(), f'{key}_n0':n0, f'{key}_n1':n1,
                           f'{key}_supported':n0>=MIN_NEIGHBOURS and n1>=MIN_NEIGHBOURS,
                           f'{key}_q10':np.quantile(dx,.10),f'{key}_q90':np.quantile(dx,.90),
                           f'{key}_linear':float(np.diff(np.clip(np.c_[np.ones(2),[original,changed]]@raw_linear,0,3))[0])})
            if row.home == 1 and (row.club,row.opponent) in cases:
                grid = np.arange(-4,5)/10 + a[j] if j < 3 else np.array([0,1])
                points = np.repeat(a[None,:],len(grid),axis=0)
                points[:,j] = grid
                z = forecast(points,models,mu,sigma)
                for k, point in enumerate(points):
                    trajectories.append({'club':row.club,'opponent':row.opponent,'feature':key,
                                         'value':point[j],'n':comparable_rows(point,j,x,sigma),
                                         'prediction':z[:,k].mean(),
                                         'q10':np.quantile(z[:,k],.10),'q90':np.quantile(z[:,k],.90)})
        effects.append(record)
    result=pd.DataFrame(effects)
    result.to_csv(OUT/'freeze_all_effects.csv',index=False)
    pd.DataFrame(trajectories).to_csv(OUT/'freeze_all_scenarios.csv',index=False)
    left,right=FEATURES[:2]
    # Сравниваю атаку и оборону на тех строках, где хватает примеров для обеих.
    supported = result[result[f'{left}_supported'] & result[f'{right}_supported']]
    contrast = supported[f'{left}_delta']-supported[f'{right}_delta']
    check = {
        'step':STEP, 'min_neighbours':MIN_NEIGHBOURS,
        'supported_pairs':len(supported),'total':len(test),
        'mean_attack':supported[f'{left}_delta'].mean(),
        'mean_defence':supported[f'{right}_delta'].mean(),
        'median_attack':supported[f'{left}_delta'].median(),
        'median_defence':supported[f'{right}_delta'].median(),
        'attack_larger':int((contrast>0).sum()),'defence_larger':int((contrast<0).sum()),
        'equal':int((contrast==0).sum()),
        'supported_individually':{key:int(result[f'{key}_supported'].sum()) for key in FEATURES},
        'cases': [r for r in result.to_dict('records') if r['home']==1 and (r['club'],r['opponent']) in cases],
    }
    (OUT/'freeze_all_summary.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(check,ensure_ascii=False))

if __name__=='__main__':
    main()
