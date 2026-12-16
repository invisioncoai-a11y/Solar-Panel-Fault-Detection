"""Clearly identified unverified candidates; payload-only visualization access."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def generate_candidate_suite(directory,payloads,settings):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);ids=list(payloads);first=payloads[ids[0]];paths=[]
    labels=[pid.split('_')[0] for pid in ids]
    def save(fig,name):
        path=directory/name;fig.savefig(path,dpi=settings['figure_dpi'],bbox_inches='tight');plt.close(fig);paths.append(str(path))
    for synthetic in (False,True):
        names=list(first['synthetic']['visual']) if synthetic else sorted(first['visual'])
        fig,axes=plt.subplots(len(names),len(ids)+1,figsize=(16,2.35*len(names)),squeeze=False,layout='constrained')
        for i,name in enumerate(names):
            item=first['synthetic']['visual'][name] if synthetic else first['visual'][name]
            axes[i,0].imshow(item['input'],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
            axes[i,0].set_title('Original DN',fontsize=8);axes[i,0].set_ylabel(name+('' if synthetic else '\n'+item['sample_id']),fontsize=7)
            for j,pid in enumerate(ids,1):
                item=payloads[pid]['synthetic']['visual'][name] if synthetic else payloads[pid]['visual'][name]
                axes[i,j].imshow(item['mask'],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                axes[i,j].set_title(labels[j-1]+' candidate mask',fontsize=8)
            for ax in axes[i]:ax.set_xticks([]);ax.set_yticks([])
        fig.suptitle(('SYNTHETIC ONLY' if synthetic else 'TRAINING ONLY')+': relative-intensity candidates, not verified fault locations\nR1/R3/R6B bright; R2/R4/R6D dark; R5 high-intensity partition. All original images retained.')
        save(fig,'04_synthetic_candidate_controls.png' if synthetic else '01_training_all_classes_candidates.png')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,key,title in zip(axes[:2],('mean_coverage','empty_fraction'),('Mean candidate coverage','Empty mask fraction')):
        ax.bar(labels,[p['result'].diagnostics[key] for p in payloads.values()]);ax.set_title(title);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
    for label,p in zip(labels,payloads.values()):
        values=np.sort([r['components_8'] for r in p['training_records']]);axes[2].step(values,np.arange(1,len(values)+1)/len(values),where='post',label=label)
    axes[2].set_xscale('symlog',linthresh=1);axes[2].set_ylim(0,1);axes[2].set_title('8-connected count distribution')
    axes[2].set_xlabel('Components (symlog scale)');axes[2].set_ylabel('Cumulative image fraction');axes[2].legend(fontsize=7);axes[2].grid(alpha=.2)
    fig.suptitle('TRAINING ONLY: descriptive extraction behavior; no localization ground truth')
    save(fig,'02_training_candidate_summary.png')
    classes=sorted(first['visual']);values=np.array([[next(r['mean_coverage'] for r in payloads[pid]['per_class'] if r['class_name']==name) for pid in ids] for name in classes])
    fig,ax=plt.subplots(figsize=(10,7),layout='constrained');im=ax.imshow(values,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_xticks(range(len(ids)),labels);ax.set_yticks(range(len(classes)),classes)
    for i in range(len(classes)):
        for j in range(len(ids)):ax.text(j,i,f'{values[i,j]:.3f}',ha='center',va='center',color='white' if values[i,j]<.5 else 'black',fontsize=8)
    fig.colorbar(im,ax=ax,label='Mean fraction of candidate pixels');ax.set_title('TRAINING ONLY: class-wise descriptive candidate coverage')
    save(fig,'03_training_class_coverage.png')
    return paths
