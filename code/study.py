"""Подготовка матчей, обучение трёх моделей и проверка на отложенных сезонах."""

import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from xlsxwriter import Workbook

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'results'
SIM_TABLES = ROOT / 'neurosimulator' / 'tables'
FEATURES = ['xg_for_5', 'xg_against_5', 'opponent_xg_diff_5', 'home']
LABELS = ['Свои xG', 'xG соперников', 'Форма соперника', 'Дом']
SEEDS = range(25)


def prepare():
    raw = pd.concat([pd.read_csv(x) for x in sorted((DATA/'raw').glob('epl_*.csv'))])
    cols = ['season','date','fixture_id','home','away','score',
            'home_published_xg','away_published_xg']
    data = raw[cols].drop_duplicates()
    assert len(data) == 3420 and not data.isna().any().any()
    assert not data.duplicated(['season','fixture_id']).any()
    assert (data[['home_published_xg','away_published_xg']] >= 0).all().all()
    assert (~raw.totals_unreliable).all()
    data = data.sort_values(['season','date','fixture_id'])
    records = []
    skipped = 0
    # В каждом сезоне начинаю считать историю заново.
    for season, games in data.groupby('season'):
        memory = defaultdict(lambda: deque(maxlen=5))
        for _, day in games.groupby('date'):
            updates = []
            for match in day.itertuples(index=False):
                h, a = match.home, match.away
                hg, ag = map(int, match.score.split('-'))
                hx, ax = match.home_published_xg, match.away_published_xg
                if len(memory[h]) == len(memory[a]) == 5:
                    for side, (club, other, g, ga) in enumerate([(h,a,hg,ag),(a,h,ag,hg)]):
                        xf, xa = np.mean(memory[club], axis=0)
                        of, oa = np.mean(memory[other], axis=0)
                        records.append((season, match.date, match.fixture_id, club, other,
                                        xf, xa, of-oa, 1-side, 3 if g>ga else int(g==ga)))
                else:
                    skipped += 1
                updates.extend([(h,(hx,ax)),(a,(ax,hx))])
            # Добавляю матчи в историю только после обработки всей даты.
            for club, observation in updates:
                memory[club].append(observation)
    assert 2*(len(data)-skipped) == len(records)
    return pd.DataFrame(records, columns=['season','date','fixture_id','club','opponent',*FEATURES,'points']), skipped


def fit_network(x, y, width, seed, penalty, observe=None):
    # Начальные веса случайные, смещения заданы отдельно.
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.3, (x.shape[1], width))
    bias = np.zeros(width)
    v = rng.normal(0, 0.2, width)
    c = np.array(y.mean())
    params = (w, bias, v, c)
    m = [np.zeros_like(p) for p in params]
    s = [np.zeros_like(p) for p in params]
    learning = []
    if observe is not None:
        observe(0, params)
    for epoch in range(1, 401):
        # Скрытые нейроны и прогноз на обучающих строках.
        a = np.tanh(x @ w + bias)
        error = a @ v + c - y
        learning.append(float(np.sqrt(np.mean(error**2))*3))
        # Ошибка идёт назад по слоям. Штраф применяется только к весам.
        dy = 2*error/len(y)
        dh = (dy[:, None]*v)*(1-a*a)
        grads = (x.T @ dh + 2*penalty*w, dh.sum(axis=0),
                 a.T @ dy + 2*penalty*v, dy.sum())
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = 0.9*m[i] + 0.1*g
            s[i] = 0.999*s[i] + 0.001*g*g
            p -= 0.012*(m[i]/(1-0.9**epoch))/(np.sqrt(s[i]/(1-0.999**epoch))+1e-8)
        if observe is not None:
            observe(epoch, params)
    return params, learning


def predict(x, params):
    w, b, v, c = params
    return np.clip(3*(np.tanh(x @ w+b) @ v + c), 0, 3)


def metrics(y, p):
    return {'mae': float(np.abs(y-p).mean()), 'rmse': float(np.sqrt(np.mean((y-p)**2)))}


def export_simulator(parts, curves):
    SIM_TABLES.mkdir(parents=True, exist_ok=True)
    workbook = Workbook(SIM_TABLES/'Nsim_input.xlsx')
    blank = workbook.add_format()
    for name, part in zip(['O','V','T'], parts):
        sheet = workbook.add_worksheet(name)
        sheet.write_blank(0,0,None,blank)
        sheet.write_row(0,1,['X1','X2','X3','X4','D1'])
        sheet.write_row(1,1,[*LABELS,'Очки'])
        for index,row in enumerate(part[[*FEATURES,'points']].itertuples(index=False,name=None),2):
            sheet.write_row(index,0,[f'Match {index-1}',*row])
    for label, inputs in curves.items():
        sheet = workbook.add_worksheet(label)
        sheet.write_blank(0,0,None,blank)
        sheet.write_row(0,1,['X1','X2','X3','X4'])
        sheet.write_row(1,1,LABELS)
        for index,row in enumerate(inputs,2):
            sheet.write_row(index,0,[f'Scenario {index-1}',*row.tolist()])
    workbook.close()

def main():
    data, skipped = prepare()
    OUT.mkdir(exist_ok=True)
    data.to_csv(DATA/'dataset.csv', index=False)
    train = data[data.season <= 2023]
    val = data[data.season == 2024]
    test = data[data.season == 2025].copy()
    parts = (train,val,test)
    x0 = train[FEATURES].to_numpy()
    # Среднее и разброс считаю только по обучающим матчам.
    mu, sigma = x0.mean(axis=0), x0.std(axis=0)
    x, xv, xt = [(p[FEATURES].to_numpy()-mu)/sigma for p in parts]
    y, yv, yt = [p.points.to_numpy() for p in parts]
    # Сравниваю настройки на проверочном сезоне.
    tuning = []
    for width in (2,4,8):
        for penalty in (.003,.02):
            models = [fit_network(x,y/3,width,k,penalty)[0] for k in range(3)]
            p = np.mean([predict(xv,n) for n in models], axis=0)
            tuning.append({'width':width,'l2':penalty,**metrics(yv,p)})
    best = min(tuning,key=lambda row:row['rmse'])
    # Повторяю обучение с разными весами и усредняю прогноз.
    trained = [fit_network(x,y/3,best['width'],k,best['l2']) for k in SEEDS]
    models, learning = zip(*trained)
    network = lambda z: np.mean([predict(z,n) for n in models],axis=0)
    linear = np.linalg.lstsq(np.c_[np.ones(len(x)),x],y,rcond=None)[0]
    lp = lambda z: np.clip(np.c_[np.ones(len(z)),z]@linear,0,3)
    venue = train.groupby('home').points.mean()
    baselines = {'Среднее по месту игры': (val.home.map(venue),test.home.map(venue)),
                 'Линейная модель': (lp(xv),lp(xt)),
                 'Персептрон': (network(xv),network(xt))}
    test['prediction_nn'] = network(xt)
    test['prediction_linear'] = lp(xt)
    test.to_csv(OUT/'test_predictions.csv',index=False)
    pd.DataFrame({'epoch':np.arange(1,401),'avg_train_rmse':np.mean(learning,axis=0)}).to_csv(OUT/'learning.csv',index=False)
    # Убираю по одному входу и заново обучаю сеть для сравнения.
    ablation = {}
    for j,key in enumerate(FEATURES):
        cols = np.arange(len(FEATURES)) != j
        reduced = [fit_network(x[:,cols],y/3,best['width'],k,best['l2'])[0] for k in SEEDS]
        delta = np.mean([predict(xt[:,cols],n) for n in reduced],axis=0)
        ablation[key] = metrics(yt,delta)['rmse']-metrics(yt,network(xt))['rmse']
    cases = [('Arsenal','Bournemouth'),('Everton','Liverpool')]
    clauses = []
    inputs = {}
    for club, rival in cases:
        row = test[(test.club==club)&(test.opponent==rival)&(test.home==1)].iloc[0]
        anchor = row[FEATURES].to_numpy(dtype=float)
        grid = np.round(np.linspace(*np.quantile(x0[:,0],[.05,.95]),41),4)
        scen = np.repeat(anchor[None,:],len(grid),axis=0)
        scen[:,0] = grid
        inputs[club] = scen
        context = ((np.abs((x0[:,1:3]-anchor[1:3])/sigma[1:3])<=1).all(axis=1)
                   & (x0[:,3]==anchor[3]))
        counts = ((np.abs(x0[:,0,None]-grid[None,:])<=.10)&context[:,None]).sum(axis=0)
        values = np.array([predict((scen-mu)/sigma,n) for n in models])
        curve = pd.DataFrame({'xg':grid,'n':counts,'mean':values.mean(axis=0),
                              'q10':np.quantile(values,.10,axis=0),
                              'q90':np.quantile(values,.90,axis=0)})
        for k, values_k in enumerate(values):
            curve[f'seed_{k}'] = values_k
        curve.to_csv(OUT/f'freeze_{club}.csv',index=False)
        good = curve[curve.n>=20]
        lo, hi = good.iloc[0],good.iloc[-1]
        contrast = values[:,hi.name]-values[:,lo.name]
        clauses.append({'club':club,'rival':rival,'date':row.date,'anchor':anchor.tolist(),
                        'lo':lo[['xg','mean','q10','q90','n']].to_dict(),
                        'hi':hi[['xg','mean','q10','q90','n']].to_dict(),
                        'delta':float(contrast.mean()),'delta_q10q90':np.quantile(contrast,[.10,.90]).tolist(),
                        'unsupported':int((counts<20).sum())})
    iqr = train[FEATURES[:3]].quantile([.25,.75])
    lo = iqr.loc[.25]-1.5*(iqr.loc[.75]-iqr.loc[.25])
    hi = iqr.loc[.75]+1.5*(iqr.loc[.75]-iqr.loc[.25])
    extreme = ((train[FEATURES[:3]]<lo)|(train[FEATURES[:3]]>hi)).sum()
    summary = {'matches':3420,'skipped_matches':skipped,'samples':[len(p) for p in parts],
               'classes':[p.points.value_counts().sort_index().to_dict() for p in parts],
               'venue':venue.to_dict(),'tuning':tuning,'best':best,
               'metrics':{name:{'val':metrics(yv,pv),'test':metrics(yt,pt)} for name,(pv,pt) in baselines.items()},
               'ablation':ablation,'scenarios':clauses,'iqr_flags':extreme.to_dict(),
               'corr':train[FEATURES+['points']].corr().round(3).to_dict(),
               'ranges':train[FEATURES].describe().round(4).to_dict(),
               'mean_prediction':float(test.prediction_nn.mean()), 'mean_points':float(yt.mean()),
               'train_rmse_first_last':np.mean(learning,axis=0)[[0,-1]].tolist()}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    export_simulator(parts,inputs)


if __name__ == '__main__':
    main()


