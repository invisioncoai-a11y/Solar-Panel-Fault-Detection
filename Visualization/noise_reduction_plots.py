"""Sixteen decoupled scientific figures; payloads identify training or synthetic origin."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def generate_noise_suite(out_dir,payloads,reference,image_ids,settings):
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    plt.style.use(settings['figure_style']);dpi=settings['figure_dpi'];written=[]
    data={'P0_raw_baseline':reference,**payloads};pids=list(data);classes=sorted(reference['visual_samples']['rep_12'])
    hot='Hot-Spot' if 'Hot-Spot' in classes else classes[0]
    normal='No-Anomaly' if 'No-Anomaly' in classes else classes[-1]
    def short(pid):return pid.split('_')[0]
    def save(fig,number,name):
        path=out_dir/f'{number:02d}_{name}.png';fig.savefig(path,dpi=dpi,bbox_inches='tight');plt.close(fig);written.append(str(path))
    def image(ax,array,title):
        ax.imshow(array,cmap='gray',vmin=0,vmax=255,interpolation='nearest',aspect='equal')
        ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title+'\n[0,255] DN',fontsize=9)
    def grid(number,name,selected,chosen):
        selected=[pid for pid in selected if pid in data] or ['P0_raw_baseline']
        fig,axes=plt.subplots(len(chosen),len(selected),figsize=(2*len(selected),2.9*len(chosen)),squeeze=False,layout='constrained')
        for i,c in enumerate(chosen):
            for j,pid in enumerate(selected):
                image(axes[i,j],data[pid]['visual_samples']['rep_12'][c],short(pid))
                if j==0:axes[i,j].set_ylabel(f'{c}\nID {image_ids[c]}',fontsize=9)
        fig.suptitle(name.replace('_',' ')+'\nTraining images only; fixed native-DN window; display enlargement only')
        save(fig,number,name)
    grid(1,'original_versus_all_denoising',pids,[hot,normal])
    grid(2,'all_twelve_classes',pids,classes)
    grid(3,'gaussian_sigma_comparison',['P0_raw_baseline']+[p for p in pids if p.startswith('D2')],[hot,normal])
    grid(4,'bilateral_parameter_comparison',['P0_raw_baseline']+[p for p in pids if p.startswith('D4')],[hot,normal])
    grid(5,'median_filter_examples',['P0_raw_baseline']+[p for p in pids if p.startswith('D3')],[hot,normal])
    grid(6,'wiener_filter_examples',['P0_raw_baseline']+[p for p in pids if p.startswith('D5')],[hot,normal])
    grid(7,'non_local_means_examples',['P0_raw_baseline']+[p for p in pids if p.startswith('D6')],[hot,normal])
    def synthetic_grid(number,name,key):
        ref=reference['synthetic']['visual_samples'][key]
        pairs=[('Clean synthetic',ref['clean']),('Input synthetic',ref['input'])]
        pairs.extend((short(pid),payload['synthetic']['visual_samples'][key]['output']) for pid,payload in payloads.items())
        fig,axes=plt.subplots(1,len(pairs),figsize=(2*len(pairs),4),squeeze=False,layout='constrained')
        for ax,(label,array) in zip(axes[0],pairs):image(ax,array,label)
        fig.suptitle('SYNTHETIC ONLY: '+name.replace('_',' ')+'\n'+key+'; fixed [0,255] DN; never added to the dataset')
        save(fig,number,name)
    synthetic_grid(8,'synthetic_gaussian_noise_restoration','pv_cell_grid/gaussian')
    synthetic_grid(9,'synthetic_salt_pepper_restoration','pv_cell_grid/salt_pepper')
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    for pid,payload in data.items():
        a=payload['synthetic']['visual_samples']['step_edge/none']['output'];ax.plot(np.arange(24),a.mean(axis=0),label=short(pid))
    ax.set_ylim(0,255);ax.set_xlabel('Native column index');ax.set_ylabel('Mean DN');ax.legend(ncol=5)
    ax.set_title('SYNTHETIC ONLY: noiseless step-edge response; common [0,255] range')
    save(fig,10,'synthetic_edge_preservation')
    synthetic_grid(11,'synthetic_thin_line_preservation','thin_bright_line/none')
    synthetic_grid(12,'synthetic_small_bright_region','small_bright_region/none')
    cols=min(3,len(pids));rows=int(np.ceil(len(pids)/cols))
    fig,axes=plt.subplots(rows,cols,figsize=(5*cols,3.3*rows),squeeze=False,layout='constrained')
    for ax,pid in zip(axes.ravel(),pids):
        a=data[pid]['visual_samples']['rep_12'][hot]
        ax.plot(np.arange(24),a.mean(axis=0),label='Column means');ax.plot(np.arange(40),a.mean(axis=1),label='Row means')
        ax.set_title(short(pid));ax.set_ylim(0,255);ax.set_xlabel('Native pixel index');ax.set_ylabel('Mean DN');ax.legend(fontsize=8)
    for ax in axes.ravel()[len(pids):]:ax.set_visible(False)
    fig.suptitle(f'Training-only intensity profiles: {hot}, ID {image_ids[hot]}')
    save(fig,13,'real_image_profiles')
    fig,axes=plt.subplots(1,len(pids),figsize=(2.1*len(pids),4.5),squeeze=False,layout='constrained')
    raw=reference['visual_samples']['rep_12'][hot]
    for ax,pid in zip(axes[0],pids):
        delta=data[pid]['visual_samples']['rep_12'][hot]-raw
        im=ax.imshow(delta,cmap='coolwarm',vmin=-32,vmax=32,interpolation='nearest',aspect='equal')
        ax.set_title(short(pid)+'\noutput - input');ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7,label='DN; display saturates beyond +/-32')
    fig.suptitle(f'Training-only difference maps: {hot}, ID {image_ids[hot]}\nCommon display range [-32,32]; numerical outputs are not clipped')
    save(fig,14,'real_difference_maps')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    for ax,key,title in zip(axes,['gradient_retention','peak_contrast_retention','fine_detail_retention'],
                            ['Gradient retention','Peak contrast retention','Fine-detail retention']):
        ax.bar([short(p) for p in pids],[data[p]['diagnostics'].get(key,0) for p in pids],color='#245b78')
        ax.axhline(1,color='#b85432',linestyle='--',label='Unchanged');ax.set_title(title);ax.legend();ax.tick_params(axis='x',rotation=45)
    fig.suptitle('Training-only smoothing indicators; descriptive ratios, no universal adverse-effect threshold')
    save(fig,15,'oversmoothing_diagnostics')
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained');positions=np.arange(len(pids))
    for ax,key,title in zip(axes,['rmse_dn','ssim','edge_strength_retention'],['Synthetic RMSE (DN)','Synthetic SSIM','Synthetic edge retention']):
        for delta,noise,color in [(-.18,'gaussian','#245b78'),(.18,'salt_pepper','#b85432')]:
            values=[]
            for pid in pids:
                selected=[r[key] for r in data[pid]['synthetic']['restoration'] if r['noise_type']==noise and r.get(key) is not None]
                values.append(float(np.mean(selected)))
            ax.bar(positions+delta,values,width=.35,label=noise,color=color)
        ax.set_xticks(positions,[short(p) for p in pids],rotation=45);ax.set_title(title);ax.legend()
    fig.suptitle('SYNTHETIC ONLY: mean across 11 clean-reference fixtures; Gaussian sigma=3 DN, salt/pepper p=0.01')
    save(fig,16,'synthetic_reference_metric_comparison')
    return written
