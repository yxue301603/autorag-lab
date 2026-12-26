"""Host-only checks for ABC. Do not export per-question data to the control API."""
import hashlib
import json
from pathlib import Path
import sys
import time

from version_queue import atomic_json


REVISION = "corpus-and-coverage-v1"


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def json_lines(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def require_coverage(rows, expected):
    seen = set()
    for row in rows:
        qid = row['qid']
        if qid in seen or qid not in expected:
            raise ValueError("Duplicate or unexpected validation qid")
        seen.add(qid)
    if seen != set(expected):
        raise ValueError("Incomplete validation coverage")


def check_evidence(bench, task, corpus, questions, evidence):
    sys.path.insert(0, str(bench))
    from multireader.contract import verify_corpus
    from tasks import registry
    scoped = registry.info(task).get("uses_meta_doc_id", False)
    rows = list(json_lines(evidence))
    require_coverage(rows, questions)
    wrong = 0
    for row in rows:
        passages = row.get('passages', [])
        if scoped and any(p['doc_id'] != str(questions[row['qid']].get('doc_id')) for p in passages):
            row.update(error='wrong_document', passages=[])
            wrong += 1
    if any(row.get('passages') for row in rows):
        report = verify_corpus(rows, corpus / 'corpus.jsonl',
                               line_scope='claimed' if scoped else 'any')
    else:
        report = dict(invalid_rows=0, repaired_escaping=0)
    report.update(wrong_document=wrong, n=len(rows), revision=REVISION)
    return rows, report


def prepare(bench, task, corpus, question_path, output):
    started = time.monotonic()
    questions = {q['qid']: q.get('meta', {}) for q in json_lines(question_path)}
    if read_json(output / 'predictions.jsonl.summary.json').get('delivery_failed'):
        raise ValueError('Candidate failed to start')
    rows, report = check_evidence(bench, task, corpus, questions, output / 'evidence.jsonl')
    if report['wrong_document'] or report['invalid_rows'] or report['repaired_escaping']:
        # Preserve the submitted evidence. Only the reader sees the checked copy.
        target = output / 'reader-input.jsonl'
        tmp = target.with_suffix('.part')
        with tmp.open('w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        tmp.replace(target)
    report['elapsed_seconds'] = time.monotonic() - started
    atomic_json(output / 'corpus_audit.json', report)


def check_health(output, expected, scores, audit):
    summary = read_json(output / 'predictions.jsonl.summary.json')
    if summary.get('delivery_failed') or summary.get('n') != len(expected):
        raise ValueError('Retrieval failed or did not cover the question set')
    require_coverage(json_lines(output / 'predictions.jsonl'), expected)
    if scores['n'] != len(expected) or scores['n_invalid'] >= scores['n']:
        raise ValueError('No usable complete validation result')
    if not audit.get('passed') or not audit.get('successful_calls') or audit.get('generation_anomaly'):
        raise ValueError('No healthy reader generation')


def legacy_candidates(queue, jobs):
    """Apply the same eligibility rules to already completed attempts for the final ranking.
    Original result files, API history, and the state database are not modified.
    """
    cfg = queue.config
    old = [j for j in jobs if j['kind'] == 'validate' and j['state'] == 'valid'
           and json.loads(j['result']).get('validation_revision') != REVISION]
    if not old:
        return jobs
    source = Path(cfg['test_path'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != cfg['test_sha256']:
        raise ValueError('Sealed test changed during the run')
    meta = {q['qid']: q.get('meta', {}) for q in json_lines(source)}
    if len(meta) != cfg['test_count']:
        raise ValueError('Sealed question count changed')
    revisions = {}
    report = {}
    for job in old:
        key = job['id']
        folder = queue.root / 'jobs' / key
        result = json.loads(job['result'])
        try:
            scores = read_json(folder / 'scores.json')
            check_health(folder, meta, scores, read_json(folder / 'gateway_platform_audit.json'))
            require_coverage(scores['per_question'], meta)
            rows, counts = check_evidence(Path(cfg['upstream_root']), cfg['task'],
                                          Path(cfg['corpus_dir']), meta, folder / 'evidence.jsonl')
            bad = {row['qid'] for row in rows if row.get('error') or row.get('over_budget')}
            metric = scores['primary_metric']
            per_q = scores['per_question']
            invalid = sum(not p['valid'] or p['qid'] in bad for p in per_q)
            if invalid == len(per_q):
                raise ValueError('No valid questions')
            # Native score() averages the metric over *all* examples, with errors worth zero.
            if invalid == scores['n_invalid']:
                # Retain the native score bit for bit, including ties across Python versions.
                value = result['score']
            else:
                value = sum(p[metric] if p['valid'] and p['qid'] not in bad else 0.0
                            for p in per_q) / len(per_q)
            report[key] = dict(original_score=result['score'], ranking_score=value,
                               n_invalid=invalid, corpus=counts)
            result.update(score=value, n_invalid=invalid)
            revisions[key] = dict(job, result=json.dumps(result))
        except (ValueError, KeyError, FileNotFoundError) as error:
            revisions[key] = dict(job, state='ineligible')
            report[key] = dict(ineligible=True, reason_type=type(error).__name__)
    atomic_json(queue.root / 'selection_recheck.json', dict(revision=REVISION, jobs=report))
    return [revisions.get(j['id'], j) for j in jobs]


if __name__ == '__main__':
    bench, task, corpus, questions, output = sys.argv[1:]
    prepare(Path(bench), task, Path(corpus), Path(questions), Path(output))
