"""Record the completed visual inspection; detect later figure changes."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Results/phase5_4_implementation'
PLOTS = ROOT / 'dataset/processed/preprocessing/clean_19972/noise_reduction_comparison/visualizations'


def main():
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(PLOTS.glob('*.png'))}
    assert len(hashes) == 16
    target = OUT / 'visual_qa.json'
    if target.exists():
        previous = json.loads(target.read_text(encoding='utf-8'))
        assert previous['reviewed_figure_sha256'] == hashes, 'A reviewed figure changed; inspect again.'
        print('All 16 reviewed figure hashes remain identical.')
        return
    report = {
        'status': 'PASS',
        'review_method': 'Assistant visual inspection of all sixteen figures in a contact sheet and six full-resolution figures.',
        'contact_sheet': 'Results/phase5_4_implementation/figure_contact_sheet.png',
        'full_resolution_figures_reviewed': [
            '02_all_twelve_classes.png', '09_synthetic_salt_pepper_restoration.png',
            '11_synthetic_thin_line_preservation.png', '13_real_image_profiles.png',
            '14_real_difference_maps.png', '16_synthetic_reference_metric_comparison.png'],
        'observations': [
            'All sixteen figures render; titles distinguish training-only examples from isolated synthetic references.',
            'The full class gallery includes twelve classes, original sample IDs and all eight independent configurations.',
            'Image panels preserve the native 24:40 aspect ratio with explicit fixed [0,255] DN display windows.',
            'Real horizontal/vertical profiles use common [0,255] axes and distinguish row means from column means.',
            'Difference maps use a common [-32,32] DN display scale and explicitly label display saturation.',
            'The noiseless thin-line panel visibly shows median removal and attenuation by spatial averaging.',
            'The salt/pepper example shows residual impulses under bilateral/NLM and lost grid detail under median filtering.',
            'Synthetic metric plots label the eleven-fixture population and both prescribed noise conditions.',
            'No overlapping labels, missing panels or other layout defects requiring revision were found.'
        ],
        'reviewed_figure_sha256': hashes
    }
    target.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('Recorded completed visual review for all 16 figures.')


if __name__ == '__main__':
    main()
