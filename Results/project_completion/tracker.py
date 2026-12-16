"""Single writer for human and machine-readable recovery checkpoints."""
from pathlib import Path
from datetime import datetime, timezone
import json

ROOT=Path(__file__).resolve().parents[2]
PATH=ROOT/'Results/project_completion/progress.json'

def update(operation, active=None, phase_updates=None, **fields):
    value=json.loads(PATH.read_text(encoding='utf-8'))
    value.update(fields)
    value['updated_utc']=datetime.now(timezone.utc).isoformat()
    value['last_successfully_completed_operation']=operation
    if active is not None: value['current_active_phase']=active
    for phase,changes in (phase_updates or {}).items():
        next(row for row in value['phases'] if row['phase']==phase).update(changes)
    if operation not in value['completed_tasks']: value['completed_tasks'].append(operation)
    temporary=PATH.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    temporary.replace(PATH)
    lines=['# Project Completion Tracker','',
        'Machine-readable checkpoint: `Results/project_completion/progress.json`.',
        '',f"Current phase: **{value['current_active_phase']}**.",
        f"Last completed operation: {operation}.",
        f"Next action: {value['next_action']}.",
        '', '| Phase | Description | Implementation Status | Execution Status | Verification Status | Remaining Work |',
        '|---|---|---|---|---|---|']
    for row in value['phases']:
        lines.append('| '+' | '.join(str(row[key]) for key in ('phase','description','implementation_status','execution_status','verification_status','remaining_work'))+' |')
    lines+=['','## Execution checkpoint','',f"Test partition: {value['test_partition_status']}.",
        f"Training checkpoints: {len(value['training_checkpoints'])}."]
    for field in ('current_execution_commands','detected_blockers'):
        lines+=['',field.replace('_',' ').capitalize()+':']
        lines+=['','```json',json.dumps(value[field],indent=2),'```']
    (ROOT/'Documentation/Implementation/PROJECT_COMPLETION_TRACKER.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return value
