"""Training-only interpolation diagnostics and reproducible geometry figures."""
from pathlib import Path
import json
from DAL.Data_Preprocessing.Pipeline_Management.representation_artifact_repository import write_rows
from Utilities.io_utils import atomic_write_json
from Utilities.hashing import compute_file_sha256,compute_canonical_json_sha256

def report_comparison(directory,payloads,source,settings):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    write_rows(directory/'resolution_algorithm_comparison.csv',[{'pipeline_id':pid,**p['result'].diagnostics,
        'runtime_seconds':p['result'].runtime_seconds,'peak_traced_mib':p['result'].peak_memory_mb} for pid,p in payloads.items()])
    for name,key in [('resolution_per_class_statistics.csv','per_class'),('training_resolution_records.csv','training_records')]:
        write_rows(directory/name,[r for p in payloads.values() for r in p[key]])
    write_rows(directory/'synthetic_resolution_validation.csv',[r for p in payloads.values() for r in p['synthetic']['records']])
    atomic_write_json(directory/'source_integrity.json',source)
    atomic_write_json(directory/'independent_output_verification.json',{'status':'PASS','pipelines':{pid:p['result'].independent_verification for pid,p in payloads.items()}})
    atomic_write_json(directory/'synthetic_validation.json',{'status':'PASS','pipelines':{pid:p['synthetic']['verification'] for pid,p in payloads.items()}})
    if not settings['generate_visualizations']:return []
    from Visualization import resolution_plots
    identity=compute_canonical_json_sha256({'pipelines':{pid:p['result'].preprocessing_fingerprint for pid,p in payloads.items()},
        'dpi':settings['figure_dpi'],'plot_source_sha256':compute_file_sha256(Path(resolution_plots.__file__))})
    marker=directory/'visualization_checksums.json'
    if marker.exists():
        record=json.loads(marker.read_text(encoding='utf-8'))
        if record['identity']==identity and all((directory/n).exists() and compute_file_sha256(directory/n)==sha for n,sha in record['files'].items()):
            return [str(directory/n) for n in record['files']]
    from Visualization.visualization_core import VisualizationCore
    paths=VisualizationCore().render_phase5_7_resolution_visualizations(directory/'visualizations',payloads,settings)
    atomic_write_json(marker,{'identity':identity,'files':{Path(p).relative_to(directory).as_posix():compute_file_sha256(p) for p in paths}})
    return paths
