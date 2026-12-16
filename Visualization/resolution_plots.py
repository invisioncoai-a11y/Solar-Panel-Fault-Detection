"""Scientific interpolation views. Display limits never alter saved numerical outputs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def generate_resolution_suite(out_dir,payloads,settings):
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True);paths=[];pids=list(payloads)
    labels={'S1_nearest_80x48_v1':'S1 Nearest 80x48','S2_bilinear_80x48_v1':'S2 Bilinear 80x48',
        'S3_bicubic_80x48_v1':'S3 Bicubic 80x48','S4_bilinear_224square_v1':'S4 Warp 224x224','S5_bilinear_224pad_v1':'S5 Pad 224x224'}
    def save(fig,name):
        path=out_dir/name;fig.savefig(path,dpi=settings['figure_dpi'],facecolor='white');plt.close(fig);paths.append(str(path))
    classes=sorted(payloads[pids[0]]['visual'])
    fig,axes=plt.subplots(len(classes),len(pids)+1,figsize=(3*(len(pids)+1),2.5*len(classes)),squeeze=False,layout='constrained')
    for row,name in enumerate(classes):
        item=payloads[pids[0]]['visual'][name]
        for col,array in enumerate([item['input']]+[payloads[pid]['visual'][name]['output'] for pid in pids]):
            ax=axes[row,col];ax.imshow(array,cmap='gray',vmin=0,vmax=255,interpolation='nearest',aspect='equal');ax.set_xticks([]);ax.set_yticks([])
            if row==0:ax.set_title('S0 = P0 native 40x24' if col==0 else labels[pids[col-1]])
            if col==0:ax.set_ylabel(name+'\nID '+str(item['sample_id']),fontsize=9)
    fig.suptitle('Training representatives: all original classes | display 0-255 DN only; numerical cubic overshoot retained',fontsize=14)
    save(fig,'01_training_all_classes_resolution.png')
    names=list(payloads[pids[0]]['synthetic']['visual'])
    fig,axes=plt.subplots(len(names),len(pids)+1,figsize=(3*(len(pids)+1),2.2*len(names)),squeeze=False,layout='constrained')
    for row,name in enumerate(names):
        original=payloads[pids[0]]['synthetic']['visual'][name]['input']
        for col,array in enumerate([original]+[payloads[pid]['synthetic']['visual'][name]['output'] for pid in pids]):
            ax=axes[row,col];ax.imshow(array,cmap='gray',vmin=0,vmax=255,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
            if row==0:ax.set_title('Native control' if col==0 else labels[pids[col-1]])
            if col==0:ax.set_ylabel(name.replace('_',' '),fontsize=9)
    fig.suptitle('Isolated synthetic geometry controls | no synthetic samples enter dataset manifests',fontsize=14)
    save(fig,'02_synthetic_resolution_controls.png')
    fig,axes=plt.subplots(1,3,figsize=(18,5),layout='constrained')
    axes[0].bar(['P0']+[pid.split('_')[0] for pid in pids],[3840/1024]+[p['result'].diagnostics['output_bytes_per_image']/1024 for p in payloads.values()])
    axes[0].set_ylabel('Float32 KiB per single-channel image');axes[0].set_title('Representation memory (no full collection cache)')
    rect=np.zeros((224,224),bool);rect[:,45:179]=True;axes[1].imshow(rect,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
    axes[1].set_title('S5 validity: 224x134 content\n45 columns of zero padding on each side');axes[1].set_xlabel('Canvas column');axes[1].set_ylabel('Canvas row')
    for pid in pids:
        array=payloads[pid]['synthetic']['visual']['bright_single']['output'];row=array[array.shape[0]//2]
        coordinates=(np.arange(len(row))+.5)*24/len(row)-.5
        if pid.startswith('S5'):coordinates=(np.arange(len(row))-45+.5)*24/134-.5
        axes[2].plot(coordinates,row,label=labels[pid])
    axes[2].axhline(120,color='gray',lw=.6);axes[2].set_xlim(8,17);axes[2].set_xlabel('Source x coordinate');axes[2].set_ylabel('Unclipped output DN');axes[2].set_title('Bright single-pixel horizontal profiles');axes[2].legend(fontsize=8)
    save(fig,'03_geometry_memory_and_profiles.png')
    return paths
