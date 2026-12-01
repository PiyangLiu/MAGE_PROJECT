"""Render the article and supplementary figures from their numerical source tables."""
import argparse
from pathlib import Path
import pymupdf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, INK, GREEN, PURPLE = "#346ba0", "#c55e32", "#2b323a", "#1a846d", "#834e8b"
PHASES = ("liquid", "vapor")
BRANCH = [(BLUE, "-o", "Liquid"), (ORANGE, "--s", "Vapour")]
PALETTE = ListedColormap(np.loadtxt(ROOT/"schematic/colour_scale.csv", delimiter=","))
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                     "font.size":7, "axes.linewidth":.58, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.labelpad":1.5, "xtick.major.pad":2,
                     "ytick.major.pad":2, "xtick.major.size":2.3, "ytick.major.size":2.3,
                     "lines.linewidth":.95, "pdf.fonttype":42, "savefig.dpi":220})

def read(root, key):
    return pd.read_csv(root/(key+".csv"))

class Sheet:
    """Position panels and legends in millimetres on a 180 mm page."""
    def __init__(self,height):
        self.height=height
        self.fig=plt.figure(figsize=(180/25.4,height/25.4))

    def axes(self,x,y,w,h):
        return self.fig.add_axes((x/180,1-(y+h)/self.height,w/180,h/self.height))

    def labels(self,letters,positions):
        for letter,(x,y) in zip(letters,positions):
            self.fig.text(x/180,1-y/self.height,letter,va="top",weight="bold",fontsize=8)

    def key(self,x,y,color,style,label):
        pos=(x/180,1-y/self.height)
        if style=="patch":
            handle=Patch(facecolor=color)
        else:
            marker=next((s for s in ("o","s","^","*","D") if s in style),"")
            line="--" if "--" in style else "-" if "-" in style else "none"
            handle=Line2D([],[],color=color,ls=line,marker=marker,markersize=3,
                          markerfacecolor=color if marker=="*" else "white",linewidth=.95)
        self.fig.legend([handle],[label],loc="center left",bbox_to_anchor=pos,
                        borderaxespad=0,handlelength=1.6,handletextpad=.35,
                        labelspacing=0,borderpad=0,fontsize=6.4,frameon=False)

    def save(self,out,name):
        for ext in ("pdf","png"):
            self.fig.savefig(out/f"{name}.{ext}",facecolor="white")
        plt.close(self.fig)

def size_curve(ax,table,col,label):
    for phase,(color,style,_) in zip(PHASES,BRANCH):
        branch=table[table.branch==phase]
        seq=branch[branch.model=="expansion"].sort_values("total_supports")
        selected=branch[branch.model=="selected"]
        ax.loglog(seq.total_supports,seq[col],style,color=color,ms=2.8,mfc="white")
        ax.plot(selected.total_supports,selected[col],"*",color=color,ms=5.2)
    ax.set(xlim=(55,4200),xlabel="Total supports",ylabel=label)
    if col=="composition_MAE":
        ax.set(ylim=(1e-7,6e-3),yticks=[1e-7,1e-5,1e-3])
    else:
        lo,hi=table[col].min(),table[col].max()
        ticks=[.0005,.001,.003,.01] if col.startswith("mean_relative_potential") else [.001,.003,.01,.03]
        ax.set_yticks(ticks,labels=[f"{x:g}" for x in ticks])
        ax.set_ylim(.76*lo,1.24*hi)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())

def rain(ax,table,col,label,rng):
    for row,(phase,(color,_,_)) in zip([2,1],zip(PHASES,BRANCH)):
        values=table.loc[table.branch==phase,col].to_numpy()
        logv=np.log10(values)
        count,edge=np.histogram(logv,bins=np.linspace(logv.min(),logv.max(),45))
        density=np.convolve(count,np.array([1,2,3,2,1])/9,"same")
        pos=10**np.r_[edge[0],(edge[:-1]+edge[1:])/2,edge[-1]]
        ax.fill_between(pos,row,row+.44*np.r_[0,density/density.max(),0],color=color,alpha=.24)
        ax.plot(pos,row+.44*np.r_[0,density/density.max(),0],color=color,lw=.75)
        sample=rng.choice(values,320,replace=False)
        ax.scatter(sample,row-.18-.1*rng.random(320),s=2,color=color,alpha=.48,lw=0)
        q=np.quantile(values,[.25,.5,.75],method="hazen")
        ax.plot(q[[0,2]],[row,row],color=color,lw=1.7)
        ax.plot(q[1],row,"D",ms=3.2,mfc="white",color=color)
    ax.set(xscale="log",xlim=(1e-11,1),ylim=(.6,2.51),yticks=[1,2],
           yticklabels=["Vapour","Liquid"],xticks=10.**np.arange(-10,1,2),xlabel=label)
    ax.xaxis.set_minor_locator(NullLocator())

def binary(root,out):
    sh=Sheet(112)
    t=read(root,"Figure2/coexistence_reference_grid")
    ax=sh.axes(14,18,59,74)
    def curves(a,t):
        p=t.P_Pa/1e6
        for key,ref,color,marker in [("x","-",BLUE,"o"),("y","--",ORANGE,"s")]:
            a.plot(t[key+"_reference"],p,ref,color=INK)
            a.plot(t[key+"_MAGE"],p,marker,color=color,ms=2.7,mfc="white")
    curves(ax,t)
    ax.set(xlim=(0,1),ylim=(.42,5.1),xlabel="Methane mole fraction",ylabel="Pressure (MPa)")
    ax.add_patch(Rectangle((.014,.51),.037,.58,fill=False,ls=":",color=".5",lw=.7))
    ax.plot([.051,22/59],[1.09,5.1-38/74*4.68],":",c=".65",lw=.6)
    zoom=sh.axes(36,56,22,19)
    low=t[t.P_Pa<=1.05e6]
    zoom.plot(low.x_reference,low.P_Pa/1e6,color=INK)
    zoom.plot(low.x_MAGE,low.P_Pa/1e6,"o",color=BLUE,ms=2.3,mfc="white")
    zoom.set(xlim=(.014,.051),ylim=(.51,1.09),xticks=[.02,.035,.05],yticks=[.55,.8,1.05])
    zoom.tick_params(labelsize=5.4,direction="in")
    zoom.spines[["top","right"]].set_visible(True)
    for x,y,c,s,l in [(15,10,INK,"-","PR liquid"),(43,10,INK,"--","PR vapour"),(15,15,BLUE,"o","MAGE liquid"),(43,15,ORANGE,"s","MAGE vapour")]:
        sh.key(x,y,c,s,l)
    b=read(root,"Figure2/binary_branch_errors")
    rng=np.random.default_rng(187)
    rain(sh.axes(97,8,77,16),b,"phi_relative_error","Relative potential error",rng)
    rain(sh.axes(97,37,77,16),b,"concentration_relative_error","Relative density-vector error",rng)
    g=read(root,"Figure2/coexistence_midpoints")
    a=sh.axes(91,67,30,25)
    a.plot(g.P_Pa/1e6,g.pressure_gap_at_reference_dual_Pa,".-",color=PURPLE,lw=.6,ms=3)
    a.set(xlabel="Pressure (MPa)",ylabel="Pressure gap (Pa)",ylim=(0,3.5))
    size_curve(sh.axes(143,67,32,25),read(root,"SupportCount/errors_by_size"),"composition_MAE","Endpoint MAE")
    sh.labels("abcde",[(9,3),(90,3),(90,32),(86,63),(138,63)])
    sh.save(out,"Figure2")

def edge_points(x):
    return np.r_[x[0],(x[:-1]+x[1:])/2,x[-1]]

def noniso(root,out):
    sh=Sheet(123)
    a=sh.axes(15,15,87,49)
    t=read(root,"Figure3/five_isotherms")
    for i,((temp,g),c) in enumerate(zip(t.groupby("T_K"),[BLUE,"#2e8aa8",GREEN,"#b38524",ORANGE])):
        for k,style in [("x","-"),("y","--")]:
            a.plot(g[k+"_reference"],g.P_Pa/1e6,style,color=c)
            a.plot(g[k+"_MAGE"].iloc[::8],g.P_Pa.iloc[::8]/1e6,"o",ms=2.6,mfc="white",color=c)
        sh.key(15+18*i,12.6,c,"-",f"{temp:g} K")
    a.set(xlabel="Methane mole fraction",ylabel="Pressure (MPa)",ylim=(.8,7.2))
    g=read(root,"Figure3/coexistence_grid")
    g["err"]=np.maximum(abs(g.x_MAGE-g.x_reference),abs(g.y_MAGE-g.y_reference))
    z=g.pivot(index="P_Pa",columns="T",values="err")
    a=sh.axes(123,17,42,45)
    im=a.pcolormesh(edge_points(z.columns.to_numpy()),edge_points(z.index.to_numpy()/1e6),
                    np.log10(z),cmap=PALETTE,vmin=-6.2,vmax=-2.3,rasterized=True)
    cb=sh.fig.colorbar(im,cax=sh.axes(167,17,2,45),ticks=[-6,-5,-4,-3])
    cb.set_ticklabels([r"$10^{%d}$"%k for k in [-6,-5,-4,-3]])
    a.set(xlabel="Temperature (K)",ylabel="Pressure (MPa)")
    b=read(root,"Figure3/noniso_branch_errors")
    for x,w,col,label in [(15,87,"energy_absolute_error_J_mol","Energy MAE (J mol$^{-1}$)"),(123,49,"concentration_relative_error","Mean relative density error")]:
        a=sh.axes(x,87,w,23)
        for ph,(c,s,_) in zip(PHASES,BRANCH):
            mean=b[b.branch==ph].groupby("T_K")[col].mean()
            a.plot(mean.index,mean,s,c=c,ms=2.8,mfc="white")
        a.set(xlim=(292,353),ylim=(0,a.get_ylim()[1]*1.08),xlabel="Temperature (K)",ylabel=label)
    sh.key(50,84.6,BLUE,"-o","Liquid")
    sh.key(77,84.6,ORANGE,"--s","Vapour")
    sh.labels("abcd",[(8,7.5),(118,7.5),(8,79.5),(118,79.5)])
    sh.save(out,"Figure3")

def gerg(root,out):
    sh=Sheet(130)
    d=read(root,"Figure4/gerg_random")
    a=sh.axes(5,7,90,65)
    h=np.sqrt(3)/2
    for u in [.25,.5,.75]:
        for x,y in [([u/2,1-u/2],[h*u,h*u]),([u,(1+u)/2],[0,h*(1-u)]),([1-u,(1-u)/2],[0,h*(1-u)])]:
            a.plot(x,y,c="#d2d8db",lw=.45)
    a.plot([0,1,.5,0],[0,0,h,0],c=INK)
    m=(d.z_CH4-.09)/.42
    x=(d.z_nC4-.14)/.42+.5*m
    y=h*m
    two=d.mage_class=="two-phase"
    a.scatter(x[~two],y[~two],s=5,facecolors="none",edgecolors="#858f96",lw=.4)
    im=a.scatter(x[two],y[two],s=5,c=d.loc[two,"mage_beta"],lw=0,cmap=PALETTE,vmin=0,vmax=1)
    a.set(xlim=(-.10,1.10),ylim=(-.105,.96),aspect="equal")
    a.axis("off")
    for xx,yy,txt in [(.5,h+.04,"CH$_4$  0.51"),(.015,-.055,"CO$_2$  0.77"),(.985,-.055,"n-C$_4$  0.56")]:
        a.text(xx,yy,txt,ha="center",va="center")
    sh.key(20,17,"#858f96","o","Single phase")
    cb=sh.fig.colorbar(im,cax=sh.axes(19,75,61,2),orientation="horizontal",ticks=[0,.5,1])
    cb.set_label("MAGE vapour mole fraction")
    a=sh.axes(119,12,50,50)
    tw=d[d.reference_class=="two-phase"]; worst=tw.loc[tw.beta_absolute_error.idxmax()]
    a.scatter(tw.reference_beta,tw.mage_beta,s=5,color="#5ea3ba",lw=0)
    a.plot([-.02,1.02],[-.02,1.02],"--",color="#55666e",lw=.65)
    a.plot(worst.reference_beta,worst.mage_beta,"o",color=ORANGE,mfc="none",ms=6)
    a.set(xlim=(-.035,1.035),ylim=(-.035,1.035),xticks=np.arange(5)/4,yticks=np.arange(5)/4,
          xlabel="GERG vapour mole fraction",ylabel="MAGE vapour mole fraction")
    a=sh.axes(17,99,38,19)
    err=read(root,"Figure4/gerg_branch_errors")
    for y0,col in [(2,"phi_relative_error"),(1,"concentration_relative_error")]:
        for ph,(color,_,_),dy in zip(PHASES,BRANCH,[.11,-.11]):
            q=np.quantile(err.loc[err.branch==ph,col],[.05,.5,.95],method="hazen")
            a.plot(q[[0,2]],[y0+dy]*2,c=color,lw=1.35)
            a.plot(q[1],y0+dy,"o",c=color,ms=3.5)
    a.set(xscale="log",xlim=(1e-5,.055),xticks=10.**np.arange(-5,-1),ylim=(.5,2.5),
          yticks=[1,2],yticklabels=["Density","Potential"],xlabel="Relative error")
    a.xaxis.set_minor_locator(NullLocator())
    sh.key(18,95.6,BLUE,"-o","Liquid")
    sh.key(40,95.6,ORANGE,"-o","Vapour")
    a=sh.axes(75,98,42,20)
    f=read(root,"Figure4/lle_free_energy"); e=read(root,"Figure4/lle_classification")
    a.plot(f.composition_x,f.reduced_free_energy,c=BLUE)
    ends=[e.x_reference.iloc[0],e.y_reference.iloc[0]]
    a.plot(ends,np.interp(ends,f.composition_x,f.reduced_free_energy),"o--",color=ORANGE,ms=3.4,mfc="white")
    a.set(ylim=(-.008,.128),xlabel="Component 1 mole fraction",ylabel="Reduced free energy")
    a=sh.axes(136,98,39,20)
    for xkey,c in [("x",BLUE),("y",ORANGE)]:
        a.scatter(e.P_Pa/1e6,1e7*(e[xkey+"_MAGE"]-e[xkey+"_reference"]),s=3,color=c,lw=0)
    a.axhline(0,ls=":",color=INK,lw=.6)
    a.set(xlim=(4.47,5.54),ylim=(-2.2,2.2),xlabel="Pressure (MPa)",ylabel="Endpoint error (×10$^{-7}$)")
    sh.key(143,95.6,BLUE,"o","L1");sh.key(161,95.6,ORANGE,"o","L2")
    sh.labels("abcde",[(6,6),(114,6),(12,90.5),(70,90.5),(135,90.5)])
    sh.save(out,"Figure4")


def flow(root,out):
    sh=Sheet(164)
    t=read(root,"Figure5/pointwise")
    c=t[t.cell==1].sort_values("accepted_step")
    a=sh.axes(24,13,54,23)
    for i,((_,g),color) in enumerate(zip(c.groupby("stage_pr",sort=False),[BLUE,GREEN,ORANGE])):
        left=(g.time_s_pr.iloc[0]-g.dt_s_pr.iloc[0])/3600
        a.barh(i,g.time_s_pr.iloc[-1]/3600-left,left=left,height=.44,color=color)
    a.set(yticks=[0,1,2],yticklabels=["Two-phase feed","Liquid wash","Vapour-rich feed"],
          ylim=(2.5,-.5),xlim=(0,17),xlabel="Time (h)")
    a=sh.axes(106,13,66,23)
    a.plot(c.time_s_pr/3600,c.S_pr,color=INK,lw=1.45)
    a.plot(c.time_s_pr/3600,c.S_mage,"--",color=ORANGE)
    a.set(xlabel="Time (h)",ylabel="Gas saturation",ylim=(-.2,1.2),yticks=[0,.5,1],xlim=(0,17))
    sh.key(126,10.6,INK,"-","PR");sh.key(146,10.6,ORANGE,"--","MAGE")
    colors=["#cad4dd",BLUE,"#de8c57"]
    for x,col,name in zip([112,128,150],colors,["Liquid","Two-phase","Vapour"]):
        sh.key(x,98.1,col,"patch",name)
    for j,method in enumerate(("pr","mage")):
        a=sh.axes(22,[53,74][j],150,18)
        z=t.pivot(index="cell",columns="accepted_step",values="phase_"+method)
        codes=np.array([["liquid two vapor".split().index(v) for v in row] for row in z.values])
        a.pcolormesh(np.r_[0,c.time_s_pr/3600],np.arange(.5,7),codes,cmap=ListedColormap(colors),vmin=0,vmax=2,rasterized=True,antialiased=False)
        a.set(ylabel=method.upper()+" cell",yticks=range(1,7))
        if j:a.set_xlabel("Time (h)")
        else:a.set_xticks([])
    a=sh.axes(18,116,58,40.5)
    dz=t[["z_CH4_abs_error","z_CO2_abs_error","z_nC4_abs_error"]].to_numpy().ravel()
    for field,col in zip([t.P_relative_error,dz,t.S_abs_error],[INK,GREEN,PURPLE]):
        x=np.r_[6e-9,np.sort(np.maximum(field,1e-8)),.12]
        y=np.r_[0,np.arange(1,len(field)+1)/len(field),1]
        a.fill_between(x,y,step="post",color=col,alpha=.13,linewidth=0)
        a.step(x,y,where="post",color=col,zorder=3)
    a.set(xscale="log",xlim=(6e-9,.12),ylim=(0,1.04),xlabel="Dimensionless error",ylabel="Cumulative fraction")
    a.set_xticks([1e-8,1e-6,1e-4,1e-2],labels=[r"$\leq10^{-8}$",r"$10^{-6}$",r"$10^{-4}$",r"$10^{-2}$"])
    for x,color,name in zip([18,37,58],[INK,GREEN,PURPLE],["Pressure","Composition","Saturation"]):
        sh.key(x,113.6,color,"-",name)
    counts=read(root,"Figure5/operation_counts").set_index("operation")["count"]
    for ypos,top,ylabel,ids,labels in [
        (114.5,125,"Flash calls (10³)",["MAGE nested flashes","PR residual flash requests","PR executed flashes"],["MAGE","PR requested","PR executed"]),
        (142,545,"Evaluations (10³)",["MAGE branch evaluations","PR EOS evaluations"],["MAGE branches","PR EOS"])]:
        a=sh.axes(109,ypos,63,13.5)
        vals=counts.loc[ids].to_numpy()
        a.bar(np.arange(len(vals)),vals/1000,width=.48,color=[BLUE]+["#c2c9cf"]*(len(vals)-1),edgecolor=INK,linewidth=.55)
        for i,n in enumerate(vals):a.text(i,n/1000+.027*top,f"{n:,}",fontsize=6.2,ha="center",va="bottom")
        a.set(ylim=(0,top),xticks=range(len(vals)),xticklabels=labels,ylabel=ylabel,xlim=(-.58,len(vals)-.42))
    sh.labels("abcdef",[(14,5.5),(101,5.5),(14,51),(14,72),(14,108.5),(101,108.5)])
    sh.save(out,"Figure5")

def flow_maxima(root,out):
    d=read(root,"Supplementary_Figure_1/maximum_errors")
    sh=Sheet(94)
    for i,(p,col,field,label) in enumerate([
        ((16,8,156,35),GREEN,"composition_abs_error","Mole-fraction error"),
        ((16,60,64,21),BLUE,"P_relative_error","Relative pressure error"),
        ((108,60,64,21),PURPLE,"S_abs_error","Gas-saturation error")]):
        a=sh.axes(*p)
        a.plot(d.time_s/3600,d[field],c=col)
        if i==0:a.fill_between(d.time_s/3600,d[field],color=col,alpha=.18)
        for sec in [12000,30000]:a.axvline(sec/3600,c=".5",ls=":",lw=.7)
        a.set(xlabel="Time (h)",ylabel=label,xlim=(0,17))
    sh.labels("abc",[(11,3),(11,55),(103,55)])
    sh.save(out,"SupplementaryFigure1")

def bounds(root,out):
    sh=Sheet(65)
    d=read(root,"Supplementary_Note_2/lle_error_bound").query("branch==0")
    a=sh.axes(17,15,87,37)
    for col,c,s in [("potential_bound",BLUE,"o-"),("max_measured",ORANGE,"s--")]:
        a.semilogx(d.M,d[col],s,c=c,mfc="white",ms=3.6)
    a.set(xlabel="Supports per liquid branch",ylabel="Potential error (mol m$^{-3}$)")
    b=sh.axes(125,15,47,37)
    b.loglog(d.M,.5*d.lambda_directional*d.delta_max**2,"o-",color=PURPLE,ms=3)
    b.loglog(d.M,d.smoothing_bound,"s--",color=GREEN,ms=3)
    b.set(xlabel="Supports per branch",ylabel="Bound term (mol m$^{-3}$)",ylim=(7e-5,.12))
    for x,c,s,n in [(23,BLUE,"-o","Analytic bound"),(61,ORANGE,"--s","Measured maximum"),(126,PURPLE,"-o","Curvature"),(149,GREEN,"--s","Smoothing")]:
        sh.key(x,12.6,c,s,n)
    sh.labels("ab",[(12,7.5),(120,7.5)])
    sh.save(out,"SI_LLEErrorBounds")

def distances(root,out):
    sh=Sheet(62);a=sh.axes(16,14,90,35);b=sh.axes(127,14,46,35)
    d=read(root,"Supplementary_Note_3/support_distances")
    for j,(col,style,name) in enumerate(BRANCH):
        x=np.sort(d[f"nearest_distance_{j}"]);y=np.arange(1,len(x)+1)/len(x)
        q=np.quantile(x,[.5,.95],method="hazen")
        a.step(x,y,where="post",color=col,ls=["-","--"][j])
        a.plot(q,[.5,.95],"o",ms=3,c=col,mfc="white")
        b.plot(q,[2-j]*2,c=col)
        for k,face in enumerate([col,"white"]):b.plot(q[k],2-j,"o",c=col,mfc=face,ms=3.5)
        sh.key(34+29*j,11.6,col,["-","--"][j],name)
    a.set(xlabel="Nearest-support distance",ylabel="Cumulative fraction",xlim=(0,.36),ylim=(0,1.03))
    b.set(xlabel="Nearest-support distance",xlim=(0,.2),ylim=(.5,2.5),yticks=[1,2],yticklabels=["Vapour","Liquid"])
    sh.labels("ab",[(11,6.5),(122,6.5)]);sh.save(out,"SI_NonisothermalSupportDistance")

def partition(root,out):
    sh=Sheet(66)
    d=read(root,"Figure4/gerg_random").query("reference_class=='two-phase'").copy()
    cols=[s for s in d.columns if s.startswith(("liquid_absolute_error_","vapor_absolute_error_"))]
    d["composition_error"]=d[cols].max(axis=1);d["pressure"]=d.pressure_Pa/1e6
    bins=pd.cut(d.pressure,np.linspace(1.5,10,18),include_lowest=True)
    for dims,key,label in [((17,12,84,41),"beta_absolute_error","Vapour mole-fraction error"),
                            ((122,12,51,41),"composition_error","Largest composition error")]:
        a=sh.axes(*dims)
        a.scatter(d.pressure,d[key],s=4,c="#b0ccdB",lw=0)
        med=d.groupby(bins,observed=True)[["pressure",key]].median()
        a.plot(med.pressure,med[key],"o-",c=INK,ms=2.5,mfc="white")
        mx=d.loc[d[key].idxmax()]
        a.plot(mx.pressure,mx[key],"o",mfc="none",c=ORANGE,ms=6)
        a.set(xlabel="Pressure (MPa)",ylabel=label,xlim=(1.4,10.1),yscale="log",
              ylim=(min(1e-8,10.**np.floor(np.log10(d.loc[d[key]>0,key].min()))),1))
        a.yaxis.set_minor_locator(NullLocator())
    sh.labels("ab",[(12,7),(117,7)]);sh.save(out,"SI_GERGPartition")

def support_counts(root,out):
    sh=Sheet(108)
    t=read(root,"SupportCount/coexistence_by_size");h=read(root,"SupportCount/errors_by_size")
    a=sh.axes(16,14,156,36)
    for j,(n,col,style) in enumerate([(69,PURPLE,"-o"),(1029,ORANGE,"--s"),(3333,GREEN,"-^")]):
        u=t[t.total_supports==n].sort_values("P_Pa")
        val=np.maximum(abs(u.x_MAGE-u.x_reference),abs(u.y_MAGE-u.y_reference))
        a.semilogy(u.P_Pa/1e6,val,style,c=col,ms=3.3,mfc="white",markevery=(j,4))
        sh.key(41+35*j,11.6,col,style,f"{n} supports")
    a.set(xlabel="Pressure (MPa)",ylabel="Largest endpoint error")
    for x,col,name in [(16,"mean_relative_potential_error","Mean relative potential error"),
                       (77,"mean_relative_concentration_error","Mean relative density error"),(137,"composition_MAE","Endpoint MAE")]:
        size_curve(sh.axes(x,74,36,21),h,col,name)
    for x,c,s,n in [(51,BLUE,"-o","Liquid"),(77,ORANGE,"--s","Vapour"),(109,INK,"*","Selected model")]:sh.key(x,71.6,c,s,n)
    sh.labels("abcd",[(11,6.5),(11,66.5),(72,66.5),(132,66.5)]);sh.save(out,"SI_BinarySupportCount")

def iterations(root,out):
    sh=Sheet(63);a=sh.axes(16,15,93,35);b=sh.axes(131,15,42,35)
    for i,(method,col,style) in enumerate([("MAGE",BLUE,"-"),("PR",ORANGE,"--")]):
        t=read(root,f"Figure5/{method}_nonlinear_steps");event=t[t.phase_events>0]
        a.plot(t.time_s/3600,t.nfev,style,c=col)
        a.plot(event.time_s/3600,event.nfev,"o",c=col,ms=3,mfc="white")
        for j,u in enumerate([t,event],1):
            q=np.quantile(u.nfev,[.25,.5,.75],method="hazen");x=j+(i-.5)*.22
            b.plot([x,x],q[[0,2]],c=col,lw=1.5);b.plot(x,q[1],"o",ms=3.5,c=col)
        sh.key(36+29*i,12.6,col,style,method)
    a.set(xlabel="Time (h)",ylabel="Evaluations per step",xlim=(0,17))
    b.set(xlim=(.5,2.5),ylim=(0,55),ylabel="Evaluations per step",xticks=[1,2],xticklabels=["All steps","Event steps"])
    sh.labels("ab",[(11,7.5),(126,7.5)]);sh.save(out,"SI_FlowIterations")

def agreement(root,out):
    sh=Sheet(75);labels=["Liquid","Two-phase","Vapour"]
    for j,file in enumerate(["Figure2/binary_classification","Figure3/noniso_classification"]):
        d=read(root,file)
        def classify(s):
            return (d.z>=d["x_"+s]).astype(int)+(d.z>d["y_"+s]).astype(int)
        ref,mage=classify("reference"),classify("MAGE")
        if not (ref.eq(d.reference_label)&mage.eq(d.predicted_label)).all():raise ValueError(file)
        counts=np.zeros((3,3),int);np.add.at(counts,(ref,mage),1)
        a=sh.axes(23+88*j,11,51,49)
        a.imshow(counts>0,vmin=0,vmax=1,cmap=ListedColormap(["#f5f7fa",BLUE]),aspect="auto")
        for i,k in np.ndindex(3,3):
            a.add_patch(Rectangle((k-.5,i-.5),1,1,fill=False,ec="white",lw=1.2))
            a.text(k,i,str(counts[i,k]),ha="center",va="center",color="white" if counts[i,k] else INK,fontsize=9)
        a.set(xticks=range(3),yticks=range(3),xticklabels=labels,yticklabels=labels,xlabel="MAGE phase",ylabel="PR phase")
    sh.labels("ab",[(17,5),(105,5)]);sh.save(out,"SI_FeedPhaseAgreement")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"figure_data")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with pymupdf.open(ROOT/"schematic/Figure1.svg") as artwork:
        (args.out/"Figure1.pdf").write_bytes(artwork.convert_to_pdf())
        artwork[0].get_pixmap(dpi=220, alpha=False).save(args.out/"Figure1.png")
    for draw in (binary,noniso,gerg,flow,flow_maxima,bounds,distances,partition,support_counts,iterations,agreement):
        draw(args.data,args.out)

if __name__=="__main__":
    main()

