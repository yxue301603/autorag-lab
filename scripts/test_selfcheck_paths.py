"""Exercise the template's actual question selection and scorer, without GPU processes."""
from pathlib import Path
import subprocess
import tempfile
import unittest


TEMPLATE = Path(__file__).resolve().parents[1] / "selfcheck/self_check"


class SelfCheckPaths(unittest.TestCase):
    def test_question_path_survives_scoring_chdir(self):
        text = TEMPLATE.read_text()
        select = text[text.index("Q=${1:-"):text.index("# Leftovers")]
        sample = next(line for line in text.splitlines() if line.startswith('if [ "$N" -gt 0 ]'))
        score = text[text.index("(cd $RAGENG_ROOT &&"):text.index('$RAG_BASE_PY -c "', text.index("(cd $RAGENG_ROOT &&"))]
        self.assertIn('--questions "$Q" --out', text)
        # Keep the real command expansion and directory change, substituting
        # only the scoring executable. No sandbox, gateway or service is started.
        script = '''
set -euo pipefail
TASK=$PWD
OUT=$PWD/out
RAGENG_ROOT=$PWD/bench
TASK_NAME=test
RAG_BASE_PY=check_gold
check_gold() {
    test "$PWD" = "$RAGENG_ROOT" || return 1
    while [ "$1" != --gold ]; do shift; done
    test "$3" = --out || return 1
    cat "$2"
}
''' + select + sample + '\n' + score
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / 'bench').mkdir()
            (root / 'out').mkdir()
            for filename in ('dev.jsonl', 'two words.jsonl'):
                (root / filename).write_text('alpha\nbeta\n')
                (root / 'bench' / filename).write_text('wrong file\n')
            for args in [[], ['dev.jsonl'], ['two words.jsonl', '0'],
                         [str(root / 'two words.jsonl')], ['two words.jsonl', '1']]:
                with self.subTest(args=args):
                    run = subprocess.run(['bash','-c',script,'self_check',*args],cwd=root,
                                         capture_output=True,text=True)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertIn('score: alpha', run.stdout)
                    self.assertEqual('score: beta' in run.stdout, args[-1:] != ['1'])
                    self.assertNotIn('wrong file', run.stdout)


if __name__ == '__main__':
    unittest.main()
