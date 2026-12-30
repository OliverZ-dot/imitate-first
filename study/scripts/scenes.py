"""Figures with recorded navigation, object and arm poses. Called by draw.py."""
import numpy as np
from matplotlib.patches import Rectangle, Polygon, Circle
def scenes(D,fig,axis,save,text,tee,ink,gray,sea,orange,paper,gold):
    d=dict(np.load(D/'domains.npz'))
    f=fig(4.57)
    for j,label in enumerate(['Start','Reference goal','CEM','Projected CEM']):
        text(f,.914+1.867*j,4.4,label,ink if j<2 else [orange,sea][j-2],11,'center')
    for row in [0,1]:
        key=f'cube{row}'
        for j,im in enumerate(d[key+'_images']):
            x=.012+1.867*j;y=2.45-row*2.148
            a=axis(f,x,y,1.77,1.77,None)
            a.imshow(im,interpolation='none')
            a.axis('off')
            if j<2:
                lab=[['Lift','Higher target'],['Place','Lower target']][row][j]
                c=ink
            else:
                lab=f"t = {d[key+'_id'][j+1]}   ·   {100*d[key+'_dist'][j-2]:.1f} cm"
                c=[orange,sea][j-2]
            text(f,x+.885,y-.149,lab,c,10.35,'center')
    save(f,'cube')
    f=fig(2.29)
    for i in [0,1]:
        key=f'nav{i}'
        for j,k in enumerate(['x','y']):
            l=.008+1.87*(i*2+j)
            a=axis(f,l,.25,1.77,1.77,None)
            a.set(xticks=[],yticks=[],facecolor=paper,xlim=(10,214),ylim=(214,10),aspect='equal')
            for spine in a.spines.values():spine.set_visible(False)
            for y,b in [(14,35),(63,210)]:a.add_patch(Rectangle((107,y),10,b-y,fc='#9CABBA',ec='none'))
            for x,y,w,h in [(10,10,4,204),(10,10,204,4),(210,10,4,204),(10,210,204,4)]:
                a.add_patch(Rectangle((x,y),w,h,fc='#CCD7E0',ec='none'))
            c=[orange,sea][j]
            z=d[key+'_'+k]
            a.plot(*z.T,lw=1.4,color=c)
            a.scatter(*z[0],marker='o',s=33,fc=ink,ec='white',lw=.6,zorder=4)
            a.scatter(*d[key+'_g'],marker='*',s=130,fc=gold,ec=ink,lw=.6,zorder=5)
            a.scatter(*z[-1],marker='s',s=23,fc=c,ec='white',lw=.65,zorder=6)
            text(f,l+.885,2.168,['CEM','Projected CEM'][j],c,10.4,'center')
            text(f,l+.885,.117,f"{['Right to left','Left to right'][i]}   ·   {len(z)-1}",gray,9.7,'center')
    save(f,'nav')
    f=fig(2.14)
    for i in [0,1]:
        key='hold'+str(i);g=d[key+'_g']
        pts=np.vstack([tee(g),g[:2],*[v for k in ('x','y') for v in (d[key+'_'+k][:,:2],tee(d[key+'_'+k][0]),tee(d[key+'_'+k][-1]))]])
        x,y=(pts.max(0)+pts.min(0))*.5
        size=max(np.ptp(pts,axis=0)/np.array([1.22,1]))+60
        text(f,1.82+3.74*i,1.99,['Recovered success','Lost success'][i],ink,10.6,'center')
        for j,k in enumerate(['x','y']):
            z=d[key+'_'+k]
            l=.008+1.87*(i*2+j);a=axis(f,l,.25,1.78,1.46,None)
            a.set(xticks=[],yticks=[],facecolor=paper,xlim=(x-.61*size,x+.61*size),ylim=(y+.5*size,y-.5*size),aspect='equal')
            a.spines['bottom'].set_visible(False)
            c=[orange,sea][j]
            a.add_patch(Polygon(tee(z[0]),fc='none',ec=gray,lw=.9,ls=':'))
            a.add_patch(Polygon(tee(z[-1]),fc=c,alpha=.62,ec=c,lw=1))
            a.add_patch(Polygon(tee(g),fc='none',ec=ink,lw=1.1,ls=(0,(2.7,1.7))))
            a.plot(*z[:,:2].T,marker='o',ms=3.5,c=c,lw=1.35)
            a.scatter(*g[:2],s=54,fc='none',ec=ink,lw=1.0,zorder=5)
            text(f,l+.89,.113,['Distance','Projection'][j],c,10.15,'center')
    save(f,'hold')
