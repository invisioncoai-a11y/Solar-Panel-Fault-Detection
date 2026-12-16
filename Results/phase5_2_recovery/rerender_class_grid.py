"""Re-render only the reviewed class grid from the current production plotting block."""
from pathlib import Path
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from DAL.Data_Preprocessing.Normalization.normalization_artifact_reuse import _restore
from DAL.Data_Preprocessing.Normalization.normalization_integrity import read_json, read_rows, require
from DAL.Dataset_Loading.image_loader import load_native_image
from Utilities.hashing import compute_file_sha256, compute_bytes_sha256

root=Path(__file__).resolve().parents[2]
base=root/'dataset/processed/preprocessing/clean_19972'
representatives={}
for row in read_rows(base/'N1_fixed_scale/train_manifest.csv'):
    require(row['partition']=='train','non-training representative')
    representatives.setdefault(row['original_class_name'],row)
require(len(representatives)==12,'expected all 12 classes')
raw={}; ids={}
for name,row in representatives.items():
    path=root/'dataset/InfraredSolarModules/extracted/InfraredSolarModules'/row['original_filepath']
    require(compute_file_sha256(path)==row['file_sha256'],'representative file changed')
    loaded=load_native_image(path)
    require(loaded.decoded_ok and loaded.array.shape==(40,24) and loaded.array.dtype==np.uint8,'invalid native image')
    require(compute_bytes_sha256(loaded.array.tobytes())==row['pixel_sha256'],'representative pixels changed')
    raw[name]=loaded.array.astype(np.float32);ids[name]=row['original_image_id']
visual={'P0_raw_baseline':{'rep_12':raw}}
for directory in sorted(base.iterdir()):
    if directory.is_dir() and directory.name.startswith('N'):
        visual[directory.name]=_restore(read_json(directory/'comparison_payload.json'))['visual_samples']
require(len(visual)==8,'expected P0 and seven independent arms')

def limits(pid):
    if pid=='P0_raw_baseline':return 0.,255.,'DN [0, 255]'
    if pid in ('N1_fixed_scale','N2_image_minmax','N6_global_percentile','N7_image_percentile'):return 0.,1.,'Scaled [0, 1]'
    if pid=='N5_global_robust':return -3.,3.,'(DN-median)/IQR; display [-3,3]'
    return -3.,3.,'Z-score; display [-3,3]'

def save(fig,name):
    fig.tight_layout(rect=(0,0,1,0.965))
    fig.savefig(base/'normalization_comparison/visualizations'/name,dpi=150,bbox_inches='tight')
    plt.close(fig)

plt.style.use('seaborn-v0_8-whitegrid')
source=(root/'Visualization/data_and_feature_plots.py').read_text(encoding='utf-8')
start=source.index('    # 2. Every class under every independent pipeline')
end=source.index('    # 3. Original and normalized intensity histograms',start)
exec(compile(textwrap.dedent(source[start:end]),'production_class_grid','exec'),{
    'rep_idx_by_class':representatives,'ordered_keys':list(visual),'n_algos':len(visual),'plt':plt,
    'visual_sample_arrays':visual,'rep_image_ids':ids,'_fixed_vlim':limits,'_save':save})
print('Re-rendered grid from 12 verified training representatives and stored normalized plot samples.')
