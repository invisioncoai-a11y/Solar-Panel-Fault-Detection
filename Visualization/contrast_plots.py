"""Fourteen decoupled Phase 5.3 figures from training-only aggregate payloads."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def generate_contrast_suite(out_dir,payloads,reference,image_ids,settings):
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    plt.style.use(settings['figure_style']);dpi=settings['figure_dpi'];written=[]
    all_data={'P0_raw_baseline':reference,**payloads};pids=list(all_data)
    classes=sorted(reference['visual_samples']['rep_12'])

    def scale(pid):
        return (-3,3,'local z; display [-3,3]') if pid.startswith('C4') else (0,1,'[0,1]'+(' display /255' if pid.startswith('P0') else ''))

    def label(pid):return pid.split('_')[0]+'\n'+scale(pid)[2]

    def save(fig,name):
        path=out_dir/name
        fig.savefig(path,dpi=dpi,bbox_inches='tight');plt.close(fig);written.append(str(path))

    def grid(number,title,selected,selected_classes,low=False):
        selected=[p for p in selected if p in all_data]
        if not selected:selected=['P0_raw_baseline']
        fig,axes=plt.subplots(len(selected_classes),len(selected),figsize=(2.05*len(selected),2.9*len(selected_classes)),squeeze=False,
                              layout='constrained')
        for row,c in enumerate(selected_classes):
            for col,pid in enumerate(selected):
                ax=axes[row,col];lo,hi,_=scale(pid)
                sample=all_data[pid]['visual_samples']['low_contrast'] if low else all_data[pid]['visual_samples']['rep_12'][c]
                ax.imshow(sample,cmap='gray',vmin=lo,vmax=hi,interpolation='nearest',aspect='equal')
                ax.set_xticks([]);ax.set_yticks([])
                if row==0:ax.set_title(label(pid),fontsize=9)
                if col==0:ax.set_ylabel('Lowest raw contrast' if low else f'{c}\nID {image_ids[c]}',fontsize=9)
        fig.suptitle(title+'\nTraining only; fixed labelled scales; enlargement for display',fontsize=12)
        save(fig,f'{number:02d}_{title.lower().replace(" ","_").replace("/","_")}.png')

    normal='No-Anomaly' if 'No-Anomaly' in classes else classes[-1]
    hot='Hot-Spot' if 'Hot-Spot' in classes else classes[0]
    grid(1,'P0 versus all contrast variants',pids,[hot,normal])
    grid(2,'All twelve classes',pids,classes)
    grid(3,'Histogram equalization', ['P0_raw_baseline']+[p for p in pids if p.startswith('C1')],[hot,normal])
    grid(4,'CLAHE grid counts',['P0_raw_baseline']+[p for p in pids if p.startswith(('C2A','C2B'))],[hot,normal])
    grid(5,'CLAHE clip limits',['P0_raw_baseline']+[p for p in pids if p.startswith(('C2A','C2C'))],[hot,normal])
    grid(6,'Gamma conventions',['P0_raw_baseline']+[p for p in pids if p.startswith('C3')],[hot,normal])
    grid(7,'Local contrast windows',['P0_raw_baseline']+[p for p in pids if p.startswith('C4')],[hot,normal])
    grid(8,'Low contrast training example',pids,[normal],low=True)
    focus=[c for c in ('Hot-Spot','Hot-Spot-Multi','Diode','Diode-Multi') if c in classes]
    grid(9,'Hot Spot and Diode examples',pids,focus or [hot])

    ncols=min(5,len(pids));nrows=int(np.ceil(len(pids)/ncols))
    fig,axes=plt.subplots(nrows,ncols,figsize=(4*ncols,3.4*nrows),squeeze=False,layout='constrained')
    for ax,pid in zip(axes.ravel(),pids):
        values=all_data[pid]['visual_samples']['histogram_samples']
        edges=np.linspace(-np.sqrt(48),np.sqrt(48),65) if pid.startswith('C4') else np.linspace(0,1,65)
        ax.hist(values,bins=edges,density=True,color='#245b78',alpha=.85)
        if not pid.startswith('C4'):
            ax.hist(reference['visual_samples']['histogram_samples'],bins=np.linspace(0,1,65),density=True,
                    histtype='step',color='#b85432',label='P0 /255');ax.legend(fontsize=7)
            ax.set_xlim(0,1)
        else:ax.set_xlim(-np.sqrt(48),np.sqrt(48))
        ax.set_title(pid,fontsize=9);ax.set_xlabel('Local standardized units' if pid.startswith('C4') else 'Unit intensity')
        ax.set_ylabel('Density')
    for ax in axes.ravel()[len(pids):]:ax.set_visible(False)
    fig.suptitle('10. Training intensity distributions; C4 uses its full numeric range')
    save(fig,'10_original_and_processed_histograms.png')

    fig,axes=plt.subplots(nrows,ncols,figsize=(4*ncols,3.3*nrows),squeeze=False,layout='constrained')
    for ax,pid in zip(axes.ravel(),pids):
        arr=all_data[pid]['visual_samples']['rep_12'][hot]
        ax.plot(np.arange(24),arr.mean(axis=0),label='Column means')
        ax.plot(np.arange(40),arr.mean(axis=1),label='Row means')
        ax.set_title(pid,fontsize=9);ax.set_xlabel('Native pixel index');ax.set_ylabel('Local z' if pid.startswith('C4') else 'Unit intensity')
        ax.set_ylim((-np.sqrt(48),np.sqrt(48)) if pid.startswith('C4') else (0,1))
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(pids):]:ax.set_visible(False)
    fig.suptitle(f'11. Horizontal and vertical profiles: training {hot}, ID {image_ids[hot]}')
    save(fig,'11_spatial_intensity_profiles.png')

    short=[p.split('_')[0] for p in pids]
    fig,axes=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
    for ax,key,title in zip(axes,['mean_output_unique_levels','new_local_ties','local_order_reversals'],
                            ['Mean unique output levels','New ties in distinct adjacent pairs','Adjacent order reversals']):
        ax.bar(short,[all_data[p]['quantization'][key] for p in pids],color='#245b78');ax.set_title(title)
        ax.tick_params(axis='x',rotation=45)
    fig.suptitle('12. Training quantization and local order; counts refer to recorded diagnostic populations')
    save(fig,'12_quantization_ties_and_reversals.png')

    fig,axes=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
    for ax,key,title in zip(axes,['shape_rms','shape_entropy_bits','shape_gradient'],
                            ['RMS contrast','32-bin entropy (bits)','Mean gradient magnitude']):
        ax.bar(short,[all_data[p]['diagnostics'][key] for p in pids],color='#245b78');ax.set_title(title)
        ax.tick_params(axis='x',rotation=45)
    fig.suptitle('13. Training shape diagnostics on a common per-image min-max analysis scale')
    save(fig,'13_contrast_statistics.png')

    fig,ax=plt.subplots(figsize=(12,5),layout='constrained');x=np.arange(len(pids))
    for offset,key,name,color in [(-.18,'bright_top5pct_jaccard_mean','Brightest 5%','#b85432'),(.18,'dark_bottom5pct_jaccard_mean','Darkest 5%','#245b78')]:
        ax.bar(x+offset,[all_data[p]['information'][key] for p in pids],width=.35,label=name,color=color)
    ax.set_xticks(x,short);ax.set_ylim(0,1.05);ax.set_ylabel('Mean spatial Jaccard overlap');ax.legend()
    ax.set_title('14. Relative bright/dark rank preservation; training only\nPixel ranks are not lesion annotations; ties affect overlap')
    save(fig,'14_relative_bright_dark_preservation.png')
    return written
