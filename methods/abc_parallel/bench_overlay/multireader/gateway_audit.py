"""Report generation anomalies while preserving candidate-invalid official scoring."""
import collections
import json
from pathlib import Path


def audit(directory):
    calls=[]
    for path in Path(directory).rglob('gateway*.jsonl'):
        for line in path.read_text().split('\n'):
            if line.strip():
                row=json.loads(line)
                if row.get('event') in ('call','upstream_error'):
                    calls.append(row)
    errors=[row for row in calls if row.get('event')=='upstream_error' or row.get('status') in (401,403)]
    success=sum(row.get('status')==200 for row in calls)
    tokens=sum((row.get('usage') or {}).get('completion_tokens',0) or 0 for row in calls)
    result={'attempts':len(calls),'successful_calls':success,'completion_tokens':tokens,
            'status_counts':dict(collections.Counter(str(row.get('status')) for row in calls)),
            'platform_errors':len(errors),'passed':not errors,
            'generation_anomaly':bool(calls) and (success==0 or tokens==0),
            'diagnostic':'Zero generation requires diagnosis. Candidate HTTP 400/429 and truncated output retain official scoring.'}
    Path(directory,'gateway_platform_audit.json').write_text(json.dumps(result,indent=2))
    if errors:
        raise RuntimeError('Upstream authentication or transport failure detected by independent gateway audit')
    return result
