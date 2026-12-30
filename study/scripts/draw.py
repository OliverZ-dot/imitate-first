"""Regenerate all paper figures from the accompanying data. Python 3.10, Matplotlib 3.10, NumPy."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Polygon, Circle, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'
for p in (ROOT/'fonts').glob('*.ttf'):font_manager.fontManager.addfont(str(p))
font='Lato' if any(x.name=='Lato' for x in font_manager.fontManager.ttflist) else 'DejaVu Sans'
ink='#172F47'; blue='#335F97'; sea='#007966'; orange='#BC5028'; gray='#53697C'
gold='#F7BB36'; grid='#DCE4EA'; paper='#F2F6F8'; light='#D9EEE9'
mpl.rcParams.update({'font.family':font,'font.size':10.5,'text.color':ink,'axes.labelcolor':ink,
 'axes.labelsize':10,'xtick.color':gray,'ytick.color':gray,'xtick.labelsize':9.6,'ytick.labelsize':9.6,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':grid,
 'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'ps.fonttype':42,
 'lines.solid_capstyle':'round','lines.solid_joinstyle':'round','legend.frameon':False})
W=7.4
S=dict(np.load(D/'scenes.npz'))
def tab(name,**kw):
    with (D/(name+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in kw.items())]
def one(name,**kw):
    a=tab(name,**kw)
    assert len(a)==1,(name,kw,len(a))
    return a[0]
def col(rs,k):return np.array([float(r[k]) for r in rs])
def fig(h):return plt.figure(figsize=(W,h))
def save(f,name):
    for k in ['figures','preview']:(ROOT/k).mkdir(exist_ok=True)
    f.savefig(ROOT/'figures'/f'{name}.pdf',metadata={'CreationDate':None,'Creator':'Matplotlib'})
    f.savefig(ROOT/'preview'/f'{name}.png',dpi=172)
    plt.close(f)
def axis(f,x,y,w,h,lines='y'):
    a=f.add_axes([x/W,y/f.get_figheight(),w/W,h/f.get_figheight()])
    if lines:a.grid(axis=lines,color=grid,lw=.65)
    return a
def text(f,x,y,s,c=ink,size=10.4,align='left',weight='bold',**kw):
    f.text(x/W,y/f.get_figheight(),s,fontsize=size,color=c,ha=align,va='center',weight=weight,**kw)
def legend(f,labels,colors,styles,loc=.997):
    ls=[Line2D([],[],color=c,lw=2.1,linestyle=s) for c,s in zip(colors,styles)]
    f.legend(ls,labels,ncol=len(ls),loc='upper center',bbox_to_anchor=(.5,loc),borderaxespad=0,
             handlelength=2,handletextpad=.55,columnspacing=1.7,fontsize=10.5)
def tee(s):
    c,v=np.cos(s[4]),np.sin(s[4])
    return (np.array([[-60,0],[60,0],[60,30],[15,30],[15,120],[-15,120],[-15,30],[-60,30]])@np.array([[c,v],[-v,c]]))+s[2:4]
def frame(f,x,y,size,start,goal,path=None,color=ink,small=False):
    a=axis(f,x,y,size,size,None)
    a.set(xlim=(0,512),ylim=(512,0),aspect='equal',xticks=[],yticks=[],facecolor=paper)
    for spine in a.spines.values():spine.set_visible(False)
    s=start if path is None else path[-1]
    a.add_patch(Polygon(tee(goal),fc='#CDE6E0',ec='none'))
    if path is not None:
        v=np.vstack([start,path])
        a.plot(*v[:,:2].T,c=color,lw=1.15,alpha=.72)
        a.scatter(*start[:2],s=8,fc='white',ec=color,lw=.85,zorder=3)
    a.add_patch(Polygon(tee(s),fc=color,ec='none',zorder=3))
    a.add_patch(Polygon(tee(goal),fill=False,ec=sea,lw=1.05,ls=(0,(2,1)),zorder=4))
    a.add_patch(Circle(goal[:2],19,fill=False,ec=sea,lw=1,zorder=4))
    a.add_patch(Circle(s[:2],15,fc=gold,ec=ink,lw=.58,zorder=5))
    return a
def opening():
    f=fig(2.55)
    b,g=S['opening_start'],S['opening_goal']
    frame(f,.01,.48,1.47,b,g)
    text(f,.745,2.12,'Same start',align='center')
    text(f,.745,.30,'Goal in green',sea,9.8,'center')
    for j,(k,c) in enumerate([('swap',orange),('imit',blue)]):
        path=S['opening_'+k];y=1.28-1.20*j
        frame(f,1.70,y,1.12,b,g,path[:25],c)
        frame(f,2.90,y,1.12,path[24],g,path[25:],c)
        for x,t in [(1.70,25),(2.90,len(path))]:
            text(f,x+.055,y+1.01,f't = {t}',ink,9.1)
    a=axis(f,4.58,.43,2.65,1.69)
    a.set(xlim=(0,100),ylim=(0,90),xticks=[0,25,50,75,100],yticks=[0,25,50,75],xlabel='Commands executed')
    a.axvline(25,c=gray,ls=':',lw=.9)
    rs=tab('curve',round=0)
    for k,c,name,y in [('switched',orange,'Search first',32),('direct',blue,'Imitation',84)]:
        v=col(rs,k)
        a.step(col(rs,'step'),v,where='post',c=c,lw=2.1,ls='-' if k=='direct' else (0,(4,1.5)))
        a.text(99,y,f'{name}   {v[-1]:.1f}',ha='right',va='center',color=c,weight='bold',size=10.0)
    text(f,4.57,2.36,'Cumulative success (%)')
    save(f,'opening')
def geometry():
    f=fig(2.50)
    x=np.genfromtxt(D/'intervention.csv',delimiter=',',names=True)
    z=x[(x['checkpoint']==0)&(x['late']==1)&(x['lower']==1)]
    for j,(label,k,high) in enumerate([('A   Distance to goal','goal_px',300),('B   Distance to path','path_px',100)]):
        l=.40+2.48*j
        a=axis(f,l,.45,2.00,1.40)
        text(f,l,2.02,label)
        a.set(xlim=(0,high),ylim=(0,102),xticks=np.linspace(0,high,4 if high==300 else 5),yticks=[0,25,50,75,100],xlabel='Joint error (px)')
        for p,c,ls in [('I',blue,'-'),('S',orange,(0,(3,1.2)))]:
            d=np.sort(z[k+'_'+p])
            a.step(np.r_[0,d],100*np.arange(len(d)+1)/len(d),c=c,lw=1.95,where='post',ls=ls)
            a.scatter(np.median(d),50,fc=c,ec='white',lw=.7,s=31,zorder=5)
    a=axis(f,5.30,.45,2.03,1.40)
    text(f,5.3,2.02,'C   Later success (%)')
    a.set(xlim=(.55,4.45),ylim=(0,100),xticks=[1,2,3,4],yticks=[0,25,50,75,100],xlabel='Path distance quartile')
    rs=tab('quartiles',checkpoint=0,lower=1)
    for k,c,off,m in [('rate_I',blue,-.10,'o'),('rate',orange,.10,'s')]:
        u=100*col(rs,k)
        a.scatter(np.arange(1,5)+off,u,s=34,color=c,marker=m,zorder=4)
        for j,v in enumerate(u):
            if k=='rate':a.text(j+1+.10,v+(10 if j==3 else -10),f'{v:.0f}',ha='center',va='center',color=c,size=9.4,weight='bold')
    legend(f,['Imitation first','Search first'],[blue,orange],['-','--'],1.02)
    save(f,'geometry')
def projection():
    f=fig(2.79)
    # Toy draws from a single Gaussian in raw control units. No evaluation points.
    rng=np.random.default_rng(12); u=rng.normal(size=(24,25,2))*.09+np.array([.024,.008])
    v=u.copy();v[:,-1]=0;d=np.array([.82,.32])
    v[:,:-1]+=(d-v[:,:-1].sum(1))[:,None]/24
    w=v.mean(0)+rng.normal(size=v.shape)*v.std(0)
    assert np.allclose(v.sum(1),d)
    for j,(p,s,cap,c) in enumerate([(u,'1   Sample plans','Free endpoints',gray),(v,'2   Project each plan','Shared endpoint',sea),(w,'3   Refit by coordinate','Spread returns',orange)]):
        l=.025+2.49*j;a=axis(f,l,.30,2.36,1.51,None)
        a.set(xlim=(-.95,2.45),ylim=(-1.13,1.52),yticks=[],xticks=[],facecolor=paper)
        a.spines['bottom'].set_visible(False)
        paths=np.cumsum(np.concatenate([np.zeros((len(p),1,2)),p],axis=1),axis=1)
        for k,path in enumerate(paths):
            a.plot(*path.T,color=c,lw=.75,alpha=.27)
        for k in (0,1):a.plot(*paths[k].T,c=c,lw=1.65,alpha=.94)
        a.scatter(*paths[:,-1].T,s=10,color=c,alpha=.85)
        a.scatter(0,0,fc=ink,ec='white',lw=.6,s=32,zorder=5)
        a.scatter(*d,s=117,marker='*',fc=gold,ec=ink,lw=.58,zorder=6)
        text(f,l,2.00,s)
        text(f,l+1.18,.135,cap,c,10.35,'center')
    for j,t in enumerate(['Imitate','Search + project','Search + project','Search + project']):
        x=.02+j*1.845
        c=blue if j==0 else sea
        a=axis(f,x,2.195,1.817,.262,None)
        a.set(xticks=[],yticks=[],facecolor=c)
        a.spines['bottom'].set_visible(False)
        text(f,x+.908,2.326,t,'white',10,'center')
    for j,t in enumerate(['0','25','50   Goal gap','75','100']):
        text(f,max(.02,min(7.36,.02+j*1.845)),2.629,t,ink,9.65,['left','center','center','center','right'][j])
    save(f,'projection')
def strip(kind,label,short=False):
    f=fig(1.79)
    b,g=S[kind+'_start'],S[kind+'_goal']
    x=S[kind+'_base'];y=S[kind+'_ours']
    n=12 if short else 25
    for j,(s,p,c) in enumerate([('Initial pose',None,ink),(f'CEM at {n}',x[:n],orange),(f'CEM at {len(x)}',x,orange),
                          (f'Ours at {n}',y[:n],sea),(f'Ours at {len(y)}',y,sea)]):
        frame(f,.006+1.49*j,.020,1.417,b,g,p,c)
        text(f,.714+1.49*j,1.616,s,c,10.6,'center')
    save(f,label)
def gallery(keys,name):
    f=fig(len(keys)*2.08+.26)
    for j,h in enumerate(['Initial pose','Early search','Baseline end','Our approach','Our first hit']):
        text(f,.72+j*1.485,f.get_figheight()-.12,h,ink,10.2,'center')
    for k,(key,descr,n) in enumerate(keys):
        y=f.get_figheight()-2.29-2.08*k
        b,g=S[key+'_start'],S[key+'_goal']
        x=S[key+'_base'];z=S[key+'_ours']
        text(f,.02,y+1.84,descr)
        for j,(p,c) in enumerate([(None,ink),(x[:n],orange),(x,orange),(z[:n],sea),(z,sea)]):
            frame(f,.02+j*1.485,y+.255,1.414,b,g,p,c)
            text(f,.727+j*1.485,y+.118,'t = '+str(0 if p is None else len(p)),c,9.6,'center')
    save(f,name)

def learning():
    f=fig(2.12)
    rs=tab('rescore',source=0,plan='selected')
    x=col(rs,'predictor')
    for k,(ys,lab,ylim,fmt,c) in enumerate([
            (col(rs,'mae'),'A   Score error',(0.5,1.55),'.2f',orange),
            (100*col(rs,'rank_error'),'B   Wrong order (%)',(10,28),'.1f',blue),
            (100*np.array([float(one('summary',spec='off',label=f'P{r}-pi{0 if r<4 else r}-pfi-30-pair')['rate']) for r in x.astype(int)]),
             'C   Success (%)',(50,95),'.1f',sea)]):
        l=.37+k*2.46
        a=axis(f,l,.445,2.03,1.26)
        text(f,l,1.94,lab)
        a.set(xlim=(-.55,9.55),ylim=ylim,xticks=x,xlabel='Collection round')
        a.plot(x,ys,marker='o',color=c,ms=5.4,lw=1.85,mec='white',mew=.7)
        for i in [0,-1]:
            a.text(x[i]+(.42 if i==0 and k==2 else 0),ys[i]+(ylim[1]-ylim[0])*(.014 if i==0 and k==2 else .118),format(ys[i],fmt),color=c,ha='left' if i==0 else 'right',va='center',weight='bold')
    save(f,'learning')
def selector():
    f=fig(2.62)
    names=['Same trajectory','3 random steps','10 random steps','Reassigned goal','Longer gap']
    ds=tab('router_seeds',cohort='fresh')
    text(f,.02,2.427,'New queries');text(f,1.67,2.427,'Success (%)');text(f,5.39,2.427,'Deferred (%)')
    a=axis(f,1.7,.64,3.26,1.58,'x')
    a.set(ylim=(4.5,-.5),yticks=[],xticks=[20,40,60,80,100],xlim=(10,100))
    b=axis(f,5.39,.64,1.9,1.58,None)
    b.set(ylim=(4.5,-.5),yticks=[],xlim=(0,107),xticks=[])
    b.spines['bottom'].set_visible(False)
    for j,s in enumerate(['off','p3','p10','cross','far']):
        text(f,.02,.64+1.58*(4.5-j)/5,names[j],size=10.2,weight='normal')
        r=[v for v in ds if v['spec']==s]
        v=[col([row for row in r if row['arm']==k],'hits').sum() for k in ['basic','suffix','adaptive']]
        a.plot([min(v),max(v)],[j,j],c='#A9B9C7',lw=1.7)
        for u,c,m,d in zip(v,[orange,blue,sea],['s','^','o'],[-.155,0,.155]):
            a.scatter(u,j+d,color=c,s=39,ec='white',lw=.65,marker=m,zorder=4)
        n=col([row for row in r if row['arm']=='adaptive'],'projected').sum()
        b.barh(j,100,height=.43,color=paper)
        b.barh(j,n,height=.43,color=sea)
        b.text(n+3,j,str(int(n)),ha='left',va='center',weight='bold',color=sea)
    f.legend([Line2D([],[],color=c,ls='none',marker=m,ms=6.3) for c,m in zip([orange,blue,sea],['s','^','o'])],
             ['Continuous search','Fixed deferral + projection','Learned choice'],loc='lower center',ncol=3,
             columnspacing=1.3,handletextpad=.20,borderaxespad=0,bbox_to_anchor=(.5,-.01))
    save(f,'selector')
def transfer():
    f=fig(2.54); a=axis(f,2.25,.41,3.55,1.80,'x')
    a.set(xlim=(-40,70),ylim=(5.5,-.5),xticks=[-40,-20,0,20,40,60],yticks=[],xlabel='Change in success (points)')
    a.axvline(0,color=gray,lw=1.05)
    text(f,.01,2.385,'Task and goal gap');text(f,2.25,2.385,'Projection vs. CEM');text(f,7.35,2.385,'Estimate  [95%]',align='right')
    for j,(task,t,name) in enumerate([('pusht','default','PushT  25'),('pusht','long','PushT  50'),('tworooms','default','TwoRoom  25'),
                                ('tworooms','long','TwoRoom  100'),('cube','default','Cube  25'),('reacher','default','Reacher  25')]):
        r=one('short_pairs',run='runs',task=task,scenario=t,subset='all',arm='project',rounds=30,ref='cem',ref_rounds=30)
        u,l,h=[float(r[k]) for k in ['pp','low','high']]
        y=.41+1.80*(5.5-j)/6
        c=sea if l>0 else orange if h<0 else gray
        text(f,.015,y,name,size=10.65,weight='normal')
        a.plot([l,h],[j,j],color=c,lw=2.2)
        a.scatter(u,j,s=42,c=c,edgecolor='white',lw=.7,zorder=4)
        text(f,7.35,y,f'{u:+.1f}  [{l:.1f}, {h:.1f}]'.replace('-','−'),c,10.15,'right')
    save(f,'transfer')
def robot():
    f=fig(1.90)
    names=['Clean','Added lag','Joint offset']
    a=axis(f,1.36,.445,3.76,1.08,'x')
    a.set(xlim=(-4.1,1.1),ylim=(2.5,-.5),yticks=[],xticks=[-4,-3,-2,-1,0,1],xlabel='Change in normalized error (× 0.001)')
    a.axvline(0,color=gray,lw=1.1)
    for k,s in enumerate(['clean','lag','offset']):
        y=.445+1.08*(2.5-k)/3
        text(f,.015,y,names[k],size=10.5,weight='normal')
        r=one('follower_pairs',part='rotation',plant='mlp',stress=s,policy='defer_fb',ref='open')
        m,l,h=[float(r[v])*1000 for v in ['delta','low','high']]
        a.plot([l,h],[k,k],color=sea,lw=2.1)
        a.scatter(m,k,s=44,color=sea,ec='white',lw=.6,zorder=4)
        for i,p in enumerate(['open','defer_fb']):
            z=float(one('follower',part='rotation',plant='mlp',stress=s,policy=p)['track'])
            text(f,5.745+i*1.13,y,f'{z:.5f}',ink if not i else sea,10.7,'center')
    text(f,.01,1.72,'Test');text(f,1.36,1.72,'Deferred tracking vs. fixed plan')
    text(f,5.745,1.72,'Fixed',align='center');text(f,6.875,1.72,'Deferred',align='center')
    save(f,'robot')
def thresholds():
    f=fig(2.37)
    for k,label in enumerate(['Joint radius (px)','Required block overlap (%)']):
        t=np.loadtxt(ROOT/'values'/('area.dat' if k else 'rad.dat'))
        a=axis(f,.45+3.75*k,.45,3.13,1.56)
        a.set(ylim=(0,102),xlim=(t[0,0],t[-1,0]),yticks=[0,25,50,75,100],xlabel=label)
        for j,(c,s) in enumerate(zip([orange,blue,sea],['--',':','-'])):a.plot(t[:,0],t[:,j+1],color=c,ls=s,lw=2)
    legend(f,['Distance','Retrieval','Projection'],[orange,blue,sea],['--',':','-'],1.02)
    save(f,'thresholds')
def dualcurve():
    f=fig(2.72)
    for j,r in enumerate([0,9]):
        rs=tab('curve',round=r)
        a=axis(f,.39+3.75*j,.44,3.16,1.52)
        a.set(xlim=(0,100),ylim=(0,95),xticks=[0,25,50,75,100],yticks=[0,25,50,75],xlabel='Commands executed')
        a.axvline(25,c=gray,ls=':',lw=.9)
        for k,c,s in zip(['direct','search','switched'],[blue,sea,orange],['-','-.','--']):
            a.step(col(rs,'step'),col(rs,k),where='post',c=c,lw=1.85,ls=s)
        text(f,.39+3.75*j,2.18,('A   Offline' if j==0 else 'B   After nine rounds'))
    legend(f,['Imitation','Continuous search','Search first, then imitation'],[blue,sea,orange],['-','-.','--'])
    save(f,'dualcurve')
if __name__=='__main__':
    opening();geometry();projection();learning();selector();transfer();robot();thresholds();dualcurve()
    strip('short','short',True)
    gallery([('online','A     Round 9, three iterations per solve',25),('exclude','B     Episode exclusion, thirty iterations per solve',25)],'cases1')
    gallery([('far','C     Goal 75 commands ahead, deferred search with the offline prior',50),
             ('mixed','D     Three random actions, policy selected from the two priors',28)],'cases2')
    from scenes import scenes
    scenes(D,fig,axis,save,text,tee,ink,gray,sea,orange,paper,gold)
    from details import details
    details(ROOT,fig,axis,save,text,tab,ink,sea,gray,blue,orange,grid,paper)
