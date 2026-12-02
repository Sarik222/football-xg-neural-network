"""Учебные опыты с распознаванием букв и умножением."""

import json
import numpy as np
from study import OUT, fit_network, predict

x0 = np.array([(a,b) for a in range(1,11) for b in range(1,11)],dtype=float)
y = x0.prod(axis=1)
test = (x0[:,0]+2*x0[:,1]) % 5 == 0
center, scale = x0[~test].mean(axis=0),x0[~test].std(axis=0)
x = (x0-center)/scale
model,_ = fit_network(x[~test],y[~test]/100,16,11,.0001)
p = predict(x[test],model)/3*100
p_linear=np.c_[np.ones(sum(test)),x[test]]@np.linalg.lstsq(
    np.c_[np.ones(sum(~test)),x[~test]],y[~test],rcond=None)[0]

# Задаю три буквы в виде сетки из нулей и единиц.
glyphs = [
    ['01110','10001','10001','11111','10001','10001','10001'],
    ['11110','10001','10001','11110','10001','10001','11110'],
    ['01111','10000','10000','10000','10000','10000','01111']
]
glyphs = [np.array([int(bit) for row in g for bit in row]) for g in glyphs]
rng = np.random.default_rng(42)
weights = np.zeros((3,36))
samples=[]
for label, prototype in enumerate(glyphs):
    permutations={}
    for changes,n in [(1,3),(2,20),(4,20)]:
        keys=set()
        while len(keys)<n:
            keys.add(tuple(sorted(rng.choice(35,size=changes,replace=False))))
        permutations[changes]=sorted(keys)
    for count, keys in permutations.items():
        for key in keys:
            variant=prototype.copy()
            variant[list(key)] = 1-variant[list(key)]
            samples.append((np.r_[variant,1], label, count))
# Обучаю на вариантах с одной изменённой клеткой.
train = [(x,y) for x,y,n in samples if n==1]
for epoch in range(60):
    for i in rng.permutation(len(train)):
        sample,label = train[i]
        pred = (weights@sample).argmax()
        if pred != label:
            weights[label]+=sample
            weights[pred]-=sample
record = {'multiply': {'train': int((~test).sum()),'test':int(test.sum()),
                       'mae':float(np.abs(y[test]-p).mean()),
                       'linear_mae':float(np.abs(y[test]-p_linear).mean()),
                       'op':[[*xx,int(yy),round(float(yp),2)]
                             for xx,yy,yp in zip(x0[test].astype(int).tolist(),
                                                y[test],p) if xx in ([9,8],[6,7],[10,10])]},
          'letters': {str(k): [sum((weights@x).argmax()==y for x,y,n in samples if n==k),
                               sum(n==k for x,y,n in samples)] for k in [1,2,4]}}
(OUT/'labs.json').write_text(json.dumps(record,indent=2,default=int),encoding='utf-8')
print(record)

