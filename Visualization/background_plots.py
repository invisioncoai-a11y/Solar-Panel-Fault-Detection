"""Background figures consume diagnostic payloads; they never access dataset files."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def generate_background_suite(directory,payloads,settings):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    ids=list(payloads);first=payloads[ids[0]];classes=sorted(first['raw_samples']);files=[]
    dpi=settings['figure_dpi']
    def save(fig,name):
        path=directory/name;fig.savefig(path,dpi=dpi,bbox_inches='tight');plt.close(fig);files.append(str(path))
    def panel(ax,array,title,label=None,residual=False):
        ax.imshow(array,cmap='coolwarm' if residual else 'gray',vmin=-80 if residual else 0,vmax=80 if residual else 255,
                  interpolation='nearest',aspect='equal')
        ax.set_title(title,fontsize=8);ax.set_xticks([]);ax.set_yticks([])
        if label:ax.set_ylabel(label,fontsize=8)
    for backgrounds in (False,True):
        fig,axes=plt.subplots(len(classes),len(ids)+1,figsize=(2*(len(ids)+1),3.1*len(classes)),squeeze=False,layout='constrained')
        for i,name in enumerate(classes):
            raw=first['raw_samples'][name];panel(axes[i,0],raw,'Original [0,255] DN',name+'\nID '+str(first['sample_ids'][name]))
            for j,pid in enumerate(ids,1):
                p=payloads[pid];output=p['visual_samples'][name]
                data=raw.astype(float)-p['reconstruction_sign']*output if backgrounds else output
                panel(axes[i,j],data,pid.split('_')[0]+(' background' if backgrounds else ' residual'),residual=not backgrounds)
        fig.suptitle('TRAINING ONLY: '+('estimated backgrounds, common [0,255] display' if backgrounds else 'native residuals, common [-80,80] DN display')+
            '\nDisplay saturation only; outputs are not clipped. B3=bright magnitude; B4=dark magnitude.',fontsize=12)
        save(fig,'02_training_background_estimates.png' if backgrounds else '01_training_all_classes_residuals.png')
    names=list(first['synthetic']['visual'])
    fig,axes=plt.subplots(len(names),len(ids)+1,figsize=(2*(len(ids)+1),3*len(names)),squeeze=False,layout='constrained')
    for i,name in enumerate(names):
        panel(axes[i,0],first['synthetic']['visual'][name]['input'],'Synthetic input',name)
        for j,pid in enumerate(ids,1):panel(axes[i,j],payloads[pid]['synthetic']['visual'][name]['output'],pid.split('_')[0],residual=True)
    fig.suptitle('SYNTHETIC ONLY: background controls, native geometry\nInput [0,255]; residual display [-80,80] DN; no dataset augmentation',fontsize=12)
    save(fig,'03_synthetic_background_controls.png')
    name=classes[0];raw=first['raw_samples'][name].astype(float)
    fig,axes=plt.subplots(len(ids),2,figsize=(12,2.7*len(ids)),squeeze=False,layout='constrained')
    for i,pid in enumerate(ids):
        p=payloads[pid];y=p['visual_samples'][name].astype(float);b=raw-p['reconstruction_sign']*y
        for j,axis in enumerate((0,1)):
            ax=axes[i,j];ax.plot(raw.mean(axis=axis),label='Original');ax.plot(b.mean(axis=axis),label='Background')
            ax.plot(y.mean(axis=axis),label='Residual');ax.set_ylim(-120,260);ax.grid(alpha=.3);ax.legend(fontsize=7)
            ax.set_title(pid.split('_')[0]+' '+('column means' if axis==0 else 'row means'));ax.set_xlabel('Native pixel index');ax.set_ylabel('DN')
    fig.suptitle('TRAINING ONLY: '+name+', ID '+str(first['sample_ids'][name])+'; original, background and residual profiles')
    save(fig,'04_training_spatial_profiles.png')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,key,title in zip(axes,('edge_strength_retention','fine_detail_retention','large_area_profile_retention'),('Edge strength retention','Fine-detail retention','Broad profile retention')):
        ax.bar([pid.split('_')[0] for pid in ids],[payloads[pid]['diagnostics'][key] for pid in ids]);ax.axhline(1,color='gray',ls='--')
        ax.set_title(title);ax.set_ylabel('Ratio to original');ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
    fig.suptitle('TRAINING ONLY: descriptive attenuation; no universal acceptability threshold')
    save(fig,'05_training_pattern_attenuation.png')
    return files
