"""Paired batch effects and logged displacements. Called from draw.py."""
import numpy as np
def details(ROOT,fig,axis,save,text,tab,ink,sea,gray,blue,orange,grid,paper):
    f=fig(2.32)
    a=axis(f,.38,.52,6.95,1.39)
    a.set(xlim=(-.55,9.55),ylim=(-9.5,22),yticks=[-5,0,5,10,15,20],xticks=range(10),xticklabels=range(601,611))
    a.axhline(0,lw=.9,color=gray)
    for i,lab in enumerate(['Same path','3 steps','10 steps','Reassigned','Longer gap']):
        text(f,.38+6.95*(1.05+2*i)/10.1,.096,lab,ink,10.25,'center')
        if i%2:a.axvspan(2*i-.5,2*i+1.5,fc=paper,zorder=-2)
    r=tab('router_seeds',cohort='fresh')
    d=np.array([sum(float(v['hits'])*(1 if v['arm']=='adaptive' else -1) for v in r if int(v['seed'])==j and v['arm']!='suffix') for j in range(601,611)])*2
    for k,y in enumerate(d):
        c=sea if y>0 else gray if y==0 else orange
        a.plot([k,k],[0,y],color=c,lw=2.2)
        a.scatter(k,y,s=47,zorder=4,ec='white',lw=.65,color=c)
        a.text(k,y+(-2.75 if y<0 else 2.8),f'{y:+.0f}'.replace('-','−') if y else '0',ha='center',va='center',size=9.7,weight='bold',color=c)
    text(f,.012,2.153,'Change in success by batch (points)')
    text(f,7.36,2.153,'Learned choice vs. continuous search',gray,10.0,'right')
    save(f,'batches')
    f=fig(2.67)
    data={}
    for s in (ROOT/'values'/'real.tex').read_text().splitlines():
        k,*v=s.strip().rstrip('\\').split('&'); data[k.strip()]=[float(x) for x in v]
    fields=['Combined prior','DINO linear','DINO coordinates','DINO corrected','Cube corrected']
    labels=['Command prior','DINO linear','DINO coordinates','DINO correction','Cube correction']
    for x,w,lim,ticks,k,lab in [(2.06,2.35,(70,100),[70,80,90,100],-2,'Accuracy (%)'),(4.94,2.31,(.50,1.05),[.5,.6,.7,.8,.9,1.0],-1,'Normalized error')]:
        a=axis(f,x,.365,w,1.94,'x')
        a.set(xlim=lim,xticks=ticks,ylim=(4.5,-.5),yticks=[])
        a.axvline(data[fields[0]][k],color=gray,lw=.9,ls=':')
        text(f,x,2.51,lab)
        for i,key in enumerate(fields):
            z=data[key][k]; c=[ink,blue,blue,sea,orange][i]
            a.scatter(z,i,s=43,color=c,marker='s' if i==0 else 'o',zorder=4)
            a.text(z+(lim[1]-lim[0])*.044,i,f'{z:.1f}' if k==-2 else f'{z:.3f}',color=c,va='center',size=9.8)
            if k==-2:text(f,.02,.365+1.94*(4.5-i)/5,labels[i],c,10.4,weight='bold' if i==3 else 'normal')
    text(f,.02,2.51,'Unseen families')
    save(f,'assignment')
