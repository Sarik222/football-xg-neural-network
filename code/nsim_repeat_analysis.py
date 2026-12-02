"""Проверка выгрузок Нейросимулятора и сравнение с Python."""

import json
from lxml import etree
from openpyxl import load_workbook
import numpy as np
import pandas as pd
from plots import Plot, BLUE, COPPER, GREY
from study import OUT, ROOT

simulator = ROOT / 'neurosimulator'
root = simulator / 'results'
p=etree.parse(str(simulator/'models'/'football_40_arsenal.np4'))
baseline=etree.parse(str(simulator/'models'/'football_40.np4'))
def data(doc,name):
    return doc.xpath(f'//DataSet[@Name="{name}"]')[0]
def values(row,name):
    return [float(n.attrib['Value']) for n in row.xpath(f'./Array[@Name="{name}"]/Data')]
# Сверяю веса, чтобы таблицы и прогнозы относились к одной сети.
weights="//TrainStatus/Array/Data/@Value"
assert p.xpath(weights)==baseline.xpath(weights) and len(p.xpath(weights))==13
sc=np.array([values(r,'Input') for r in data(p,'CalcData')])
pred=np.array([values(r,'Calced')[0] for r in data(p,'CalcData')])
for key,n in [('TrainData',120),('TestData',40),('CheckData',40),('CalcData',41)]:
    assert len(data(p,key))==n
train=np.array([values(r,'Input') for r in data(p,'TrainData')])
target=np.array([values(r,'Ideal')[0] for r in data(p,'TrainData')])
test=np.array([values(r,'Input') for r in data(p,'CheckData')])
truth=np.array([values(r,'Ideal')[0] for r in data(p,'CheckData')])
pred_test=np.array([values(r,'Calced')[0] for r in data(p,'CheckData')])
wb=load_workbook(simulator/'tables'/'Nsim_trial.xlsx',read_only=True,data_only=True)
for source, matrix, y in [('O',train,target),('T',test,truth),
                           ('V',np.array([values(r,'Input') for r in data(p,'TestData')]),
                            np.array([values(r,'Ideal')[0] for r in data(p,'TestData')]))]:
    expected=np.array([r[1:] for r in list(wb[source].values)[2:]])
    assert np.allclose(expected,np.c_[matrix,y])
# Проверяю прогнозы из проекта по выгрузке с вкладки проверки.
export=load_workbook(root/'nsim_repeat_test.xlsx',read_only=True,data_only=True)
check=np.array(list(export.active.values)[1:],float)
assert np.allclose(check[:,4],truth) and np.allclose(check[:,5],pred_test)
assert np.allclose(np.array([r[1:] for r in list(wb['Arsenal'].values)[2:]]),sc)
assert np.allclose(sc[:,1:],sc[0,1:])
fit=np.linalg.lstsq(np.c_[np.ones(len(train)),train],target,rcond=None)[0]
linear=np.clip(np.c_[np.ones(len(test)),test]@fit,0,3)
pred_venue=np.array([target[train[:,3]==home].mean() for home in test[:,3]])
def errors(p):
    error=p-truth
    return {'mae':float(np.abs(error).mean()),'rmse':float(np.sqrt(np.mean(error**2)))}
sigma=train[:,1:3].std(0)
context=(np.abs(train[:,1:3]-sc[0,1:3])<=sigma).all(1)&(train[:,3]==sc[0,3])
similar=((np.abs(train[:,0,None]-sc[:,0])<=.1)&context[:,None]).sum(0)
ref=pd.read_csv(OUT/'freeze_Arsenal.csv')
assert np.allclose(ref.xg,sc[:,0])
pd.DataFrame({'xg':sc[:,0],'nsim_40':pred,'n_trial':similar,'python_full':ref['mean'],'n_full':ref.n}).to_csv(root/'nsim_arsenal_forecast.csv',index=False)
out={'simulator':errors(pred_test),'venue':errors(pred_venue),'linear':errors(linear),
     'scenario_xg':sc[[0,2,-1],0].tolist(),'scenario_prediction':pred[[0,2,-1]].tolist(),
     'scenario_max_similar':int(similar.max()),'scenario_outside_0_3':int(((pred<0)|(pred>3)).sum()),
     'scenario_prediction_at_1_5':float(pred[np.argmin(abs(sc[:,0]-1.5))])}
(root/'nsim_repeat_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
pfig=Plot(1440,615)
pfig.label(90,34,'Прогноз очков',27,'lt',bold=True)
x,y=pfig.axes((90,83,1330,455),(.65,2.50),(1,4),[.8,1.2,1.6,2.,2.4],[1,2,3,4],1,0)
pfig.d.line((90,y(3),1330,y(3)),fill=GREY,width=3)
pfig.label(1320,y(3)+18,'3 очка',22,'rt',color=GREY)
pfig.d.line(list(zip(map(x,sc[:,0]),map(y,pred))),fill=COPPER,width=7)
mask=ref.n>=20
pfig.d.line(list(zip(map(x,ref.xg[mask]),map(y,ref['mean'][mask]))),fill=BLUE,width=7)
pfig.label(709,514,'Средние свои xG за 5 матчей',26,'mm')
pfig.d.line((253,567,309,567),fill=COPPER,width=6)
pfig.label(323,567,'Нейросимулятор 5, 120 строк',25)
pfig.d.line((785,567,841,567),fill=BLUE,width=6)
pfig.label(855,567,'Python, 4614 строк',25)
pfig.save(root/'nsim_arsenal_curve.png')
print(json.dumps(out,ensure_ascii=False))

