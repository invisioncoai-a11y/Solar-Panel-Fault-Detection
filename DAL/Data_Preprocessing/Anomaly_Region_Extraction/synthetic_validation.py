"""Known constructed regions remain isolated from all real dataset manifests."""
import numpy as np
from Utilities.candidate_reference import candidate_reference,flood_fill_reference
from .components import connected_components

def fixtures():
    cases={};empty=np.zeros((40,24),bool)
    for value in (0,120,255):cases['constant_'+str(value)]={'input':np.full((40,24),value,np.uint8),'known_region':empty.copy(),'polarity':'none'}
    patterns={}
    for name,points in {'single':[(20,12)],'two_adjacent':[(20,12),(20,13)],'two_diagonal':[(20,12),(21,13)],
        'two_separated':[(5,5),(30,18)],'square2':[(20,12),(20,13),(21,12),(21,13)],
        'border':[(0,0),(0,1),(39,23)],'thin_line':[(y,12) for y in range(40)],
        'broad_tied':[(y,x) for y in range(8,32) for x in range(4,20)]}.items():
        mask=empty.copy()
        for y,x in points:mask[y,x]=True
        patterns[name]=mask
    for polarity,value in [('bright',180),('dark',60)]:
        for name,mask in patterns.items():
            x=np.full((40,24),120,np.uint8);x[mask]=value;x.setflags(write=False)
            cases[polarity+'_'+name]={'input':x,'known_region':mask.copy(),'polarity':polarity}
    return cases

def run_synthetic(pid,op):
    records=[];visual={}
    for name,item in fixtures().items():
        x=item['input'];before=x.tobytes();mask=op.transform(x);reference=candidate_reference(x,pid)
        if not np.array_equal(mask,reference) or not np.array_equal(mask,op.transform(x)) or x.tobytes()!=before:raise RuntimeError('Synthetic candidate mismatch')
        counts={}
        for connectivity in (4,8):
            labels,count=connected_components(mask,connectivity);ref_labels,ref_count=flood_fill_reference(reference,connectivity)
            if not np.array_equal(labels,ref_labels) or count!=ref_count:raise RuntimeError('Synthetic component mismatch')
            counts['components_'+str(connectivity)]=count
        target=item['known_region'];union=np.logical_or(mask,target).sum();intersection=np.logical_and(mask,target).sum()
        records.append({'pipeline_id':pid,'fixture':name,'constructed_polarity':item['polarity'],'candidate_pixels':int(mask.sum()),
            **counts,'synthetic_constructed_region_iou':float(intersection/union) if union else 1.,'reference_exact':True})
        visual[name]={'input':x.copy(),'mask':mask,'known_region':target}
    return {'records':records,'visual':visual,'verification':{'status':'PASS','synthetic_outputs':len(records),
        'component_label_references':2*len(records),'dataset_images_added':0,'real_localization_metrics':0}}
