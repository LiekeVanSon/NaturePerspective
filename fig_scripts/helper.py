"""Common methods for all macro scripts"""
import json

import numpy as np
from popsummary import PopulationResult

def open_popsummary(analysis_name):
    path = f"../data/{analysis_name}.json"
    popsum = PopulationResult(fname = path)
    return popsum

def plot_1d_ppd(ax,x,y,color,alpha=0.4,ds="default", label=None, filled=True, med=True, **kwargs):
    if med:
        ax.plot(x,np.median(y,axis=0),color=color,ds=ds, label=label,**kwargs)
        outer_linewidth = 0.3
        label=None
    else:
        # thicker outlines if no median shown
        outer_linewidth = 0.8
    if "steps" in ds:
        step=ds.split("-")[-1]
    else:
        step=None
    if filled:
        ax.fill_between(x,*np.percentile(y,[5,95],axis=0),color=color,alpha=alpha,step=step,label=label)
    else:
        outer_linewidth = None #thickest outlines if not filled
        ax.hist([],color=color,label=label)
    ax.plot(x,np.percentile(y,[5,95],axis=0).T,color=color,lw=outer_linewidth,ds=ds,**kwargs)