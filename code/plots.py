"""Диаграммы проверки модели и сценарные кривые по двум матчам."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from study import OUT

CHARTS = OUT / 'charts'
FONT = Path('C:/Windows/Fonts')
BLUE, COPPER, GREY = '#214f78','#9b4b1f','#56616b'
DARK, GRID = '#20272f','#dce2e7'


def font(n, bold=False):
    return ImageFont.truetype(str(FONT/('arialbd.ttf' if bold else 'arial.ttf')),n)


def number(n, digits=1):
    return f'{n:.{digits}f}'.replace('.',',')


class Plot:
    def __init__(self,w,h):
        self.image=Image.new('RGB',(w,h),'white')
        self.d=ImageDraw.Draw(self.image)

    def label(self,x,y,text,size=28,anchor='lm',color=DARK,bold=False):
        self.d.text((x,y),text,font=font(size,bold),fill=color,anchor=anchor)

    def axes(self,bounds,xlim,ylim,xvals,yvals,nx=1,ny=1):
        a,b,c,d=bounds
        x0,x1=xlim
        y0,y1=ylim
        x=lambda q:a+(q-x0)/(x1-x0)*(c-a)
        y=lambda q:d-(q-y0)/(y1-y0)*(d-b)
        for q in yvals:
            self.d.line((a,y(q),c,y(q)),fill=GRID,width=2)
            self.label(a-12,y(q),number(q,ny),23,'rm')
        for q in xvals:
            self.d.line((x(q),d,x(q),d+8),fill=GREY,width=2)
            self.label(x(q),d+13,number(q,nx),23,'mt')
        self.d.line((a,b,a,d,c,d),fill=GREY,width=2)
        return x,y

    def save(self,path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(path,dpi=(220,220))


def freeze():
    p=Plot(1440,633)
    summary = json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    p.label(67,23,'Прогноз очков',27,'lt',bold=True)
    p.label(780,23,'Прогноз очков',27,'lt',bold=True)
    for i,club in enumerate(['Arsenal','Everton']):
        sheet=pd.read_csv(OUT/f'freeze_{club}.csv')
        start=68+712*i
        c=(BLUE,COPPER)[i]
        p.label(start+292,60,('Арсенал - Борнмут','Эвертон - Ливерпуль')[i],30,'mm',bold=True)
        args=((.65,2.50),(.9,2.25),[.8,1.2,1.6,2.,2.4],[1.,1.4,1.8,2.2])
        x,y=p.axes((start,89,start+585,355),*args)
        # Показываю кривую там, где нашлось хотя бы 20 похожих строк.
        supported=sheet.n>=20
        anchor=summary['scenarios'][i]['anchor'][0]
        p.d.line((x(anchor),89,x(anchor),355),fill='#a2aab2',width=3)
        for ok, block in sheet.groupby((supported!=supported.shift()).cumsum()):
            if (block.n>=20).all() and len(block)>1:
                high=[(x(r.xg),y(r.q90)) for r in block.itertuples()]
                low=[(x(r.xg),y(r.q10)) for r in reversed(list(block.itertuples()))]
                p.d.polygon(high+low,fill='#aebdcc')
                p.d.line([(x(r.xg),y(r.mean)) for r in block.itertuples()],fill=c,width=6)
        for r in sheet[~supported].itertuples():
            p.label(x(r.xg),340,'×',27,'mm',color=COPPER)
        p.label(start,416,'Похожие строки обучения',22,'ls')
        x,n=p.axes((start,431,start+585,544),args[0],(0,255),args[2],[0,100,200],1,0)
        for r in sheet.itertuples():
            p.d.rectangle((x(r.xg)-4,n(r.n),x(r.xg)+4,544),fill=c if r.n>=20 else '#b77f70')
        p.d.line((start,n(20),start+585,n(20)),fill=GREY,width=2)
        p.label(start+292,611,'Средние свои xG за 5 матчей',26,'mm')
    p.save(CHARTS/'freeze.png')


def diagnostics():
    p=Plot(1440,530)
    summary = json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    rows=pd.read_csv(OUT/'test_predictions.csv')
    # Делю тестовые строки на пять групп по величине прогноза.
    rows['bin']=pd.qcut(rows.prediction_nn,5,labels=False)
    means=rows.groupby('bin')[['points','prediction_nn']].mean()
    p.label(104,33,'Факт и прогноз по пяти группам теста',30,'lt',bold=True)
    x,y=p.axes((104,100,698,438),(.72,5.28),(0,3),[1,2,3,4,5],[0,1,2,3],0,0)
    for i,row in means.iterrows():
        for offset,k,color in [(-17,'points',BLUE),(17,'prediction_nn',COPPER)]:
            p.d.rectangle((x(i+1)+offset-14,y(row[k]),x(i+1)+offset+14,438),fill=color)
    p.label(220,492,'Факт',25,color=BLUE)
    p.label(401,492,'Прогноз',25,color=COPPER)
    p.label(881,33,'Рост RMSE при исключении входа',30,'lt',bold=True)
    names=['Свои xG','Допущенные xG','Форма соперника','Дом']
    for i,(name,delta) in enumerate(zip(names,summary['ablation'].values())):
        at=101+i*87
        p.label(769,at,name,25,'lt')
        p.d.rectangle((769,at+35,769+delta*21200,at+66),fill=BLUE)
        p.label(781+delta*21200,at+48,number(delta,3),25)
    p.save(CHARTS/'diagnostics.png')


if __name__=='__main__':
    freeze()
    diagnostics()

