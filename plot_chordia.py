"""Optional visualization of a study_chordia.py JSON result (matplotlib)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    data=json.loads(args.report.read_text())
    case=data['cases']['primary']
    rows=np.asarray(case['random_distribution'])
    signal=case['matched_signal_continuous']
    fig,ax=plt.subplots(2,2,figsize=(12,7.1))
    fig.patch.set_facecolor('#101826')
    fg,muted,teal,amber,cyan='#edf3ff','#9baac0','#4bd3bc','#fac778','#7baeff'
    for a in ax.flat:
        a.set_facecolor('#172335')
        a.tick_params(colors=muted)
        for side in a.spines.values():side.set_color('#334760')
        a.grid(alpha=.22,color='#879ab4')
        a.set_axisbelow(True)
        a.title.set_color(fg)
        a.xaxis.label.set_color(muted)
    s=np.asarray(signal['series']);r=np.asarray(case['random_sample_series'])
    origin=min(s[0,0],r[0,0])-15
    a,b,c,d=ax.flat
    for series,name,color in ((s,'OIBVOL',teal),(r,'Случайный, 1 из 400',cyan)):
        xs=np.r_[0,(series[:,0]-origin)/60]
        a.step(xs,np.r_[20,series[:,2]],where='post',color=color,lw=1.6,label=name)
        b.step(xs,np.r_[0,series[:,1]],where='post',color=color,lw=1.6,label=name)
    a.axhline(20,color=amber,linestyle='--',linewidth=1.2,label='WAIT · $20')
    b.axhline(0,color=amber,linestyle='--',linewidth=1.2)
    a.legend(facecolor='#243247',labelcolor=fg,fontsize=8)
    a.set_title('Доступные деньги в стрессе, $')
    b.set_title('Накопленный P&L выходов с ценой, $')
    for axis in (a,b):axis.set_xlabel('Минуты от начала показанного прогона')
    for axis,col,key,title in ((c,3,'known_pnl_usd','Распределение P&L с ценой, $'),
                              (d,4,'stress_pnl_usd','Распределение стресс-P&L, $')):
        axis.hist(rows[:,col],bins=24,color=cyan,alpha=.64,edgecolor='#172335')
        axis.axvline(signal[key],color=teal,lw=2,label='OIBVOL')
        axis.axvline(np.median(rows[:,col]),color=amber,lw=1.5,linestyle='--',label='Медиана случайных')
        axis.set_title(title)
        axis.set_xlabel('400 симуляций: та же секунда и диапазон резерва')
    d.legend(facecolor='#243247',labelcolor=fg,fontsize=8)
    fig.text(.075,.96,'Дисбаланс покупок и продаж Pump.fun',size=20,color=fg,weight='bold')
    fig.text(.075,.924,'Архив 14 июля 2026  ·  демосчёт 20 USD  ·  фиксированная ставка 0,75 USD  ·  совпавшие окна',size=10,color=muted)
    full=case['all_signal_continuous']
    fig.text(.075,.048,f"Без отсечения несовпавших окон: P&L известных {full['known_pnl_usd']:+.2f} USD, "
             f"доступно в стрессе {full['stress_cash_usd']:.2f} USD. Это разные величины.",
             size=9,color=fg)
    fig.text(.075,.026,'Нет котировки ≠ продажа: сумма исключена из доступных денег и оценена в ноль только в стрессе.',size=9,color=muted)
    fig.subplots_adjust(left=.085,right=.97,top=.855,bottom=.152,wspace=.25,hspace=.46)
    fig.savefig(args.output,dpi=165,facecolor=fig.get_facecolor())


if __name__=='__main__':
    main()
