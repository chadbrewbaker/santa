# AI-assisted (Claude), human review required. The headline commands on synthetic specs.
import json

import pytest

pytest.importorskip('z3')
from santa import core, record, synth  # noqa: E402

X3 = {'inputs': 1, 'width': 8, 'py': lambda x: (x * 3 + 1) & 255, 'domain': lambda: ((x,) for x in range(256)),
      'doc': '3x + 1 on bytes'}


def test_search_finds_the_shortest_and_refutes_shorter():
    r = core.search('x3', X3, ['add', 'shli', 'sub'], 8, 1, 3, log=lambda *_: None)
    assert r['length'] == 3 and [x['length'] for x in r['refuted']] == [1, 2]


def test_unique_counts_every_program():
    spec = {'inputs': 1, 'width': 8, 'py': lambda x: (x * 2) & 255, 'domain': lambda: ((x,) for x in range(256))}
    progs, complete = core.unique('x2', spec, ['add', 'shli', 'mul'], 8, 1)
    shown = sorted(synth.show(p, 1)[0] for p in progs)
    assert complete and shown == ['t0 = add(x0, x0)', 't0 = mul(x0, 0x2)', 't0 = shli(x0, 1)']


def test_grammar_size():
    assert core.grammar_size(1, ['add', 'not'], 1) == 3 + 1
    assert core.grammar_size(1, ['add'], 2) == 3 * 8


def test_cli_nogo_and_record(tmp_path, capsys):
    spec = tmp_path / 's.py'
    spec.write_text("S = {'inputs': 1, 'width': 8, 'py': lambda x: (x * 3 + 1) & 255,\n"
                    "     'domain': lambda: ((x,) for x in range(256)), 'doc': '3x+1'}\n")
    out = tmp_path / 'r.json'
    assert core.main_search([f'{spec}:S', '--ops', 'add,shli,sub', '--len', '2', '--record', str(out), '--quiet'],
                            'nogo') == 0
    rec = json.load(open(out))
    assert rec['schema'] == record.SCHEMA and rec['answer']['nogo'] is True and rec['grammar']['width'] == 8
    assert rec['spec']['hash'] == record.spec_hash(core.load_spec(f'{spec}:S')[1])
    assert core.main_search([f'{spec}:S', '--ops', 'add,shli,sub', '--len', '3', '--quiet'], 'nogo') == 1


def _spec_file(tmp_path, body):
    (tmp_path / 'mine.py').write_text(body)
    return str(tmp_path / 'mine.py')


def test_a_one_input_domain_may_be_plain_numbers(tmp_path):
    from santa import record
    f = _spec_file(tmp_path, 'A = dict(inputs=1, width=8, py=lambda x: ~x & (x + 1) & 255, domain=lambda: range(256))\n'
                             'B = dict(inputs=1, width=8, py=lambda x: ~x & (x + 1) & 255, domain=lambda: ((x,) for x in range(256)))\n')
    a, b = core.load_spec(f + ':A')[1], core.load_spec(f + ':B')[1]
    assert list(a['domain']()) == list(b['domain']()) == [(x,) for x in range(256)]
    assert record.spec_hash(a) == record.spec_hash(core.load_spec(f + ':A')[1]) != record.spec_hash(b)
    out = core.search('A', a, core.ops_of('scalar'), 8, 1, 3, log=lambda m: None)
    assert out['length'] == 2


@pytest.mark.parametrize('fields, says', [
    ('inputs=1, width=8, py=lambda x: x', "lacks 'domain'"),
    ('width=8, domain=lambda: range(4)', "lacks 'inputs', 'py'"),
    ('inputs=1, width=8, py=lambda x: x, domain=range(4)', 'must be a function'),
    ('inputs=1, width=8, py=lambda x: x, domain=lambda: []', 'gives no inputs'),
    ('inputs=2, width=8, py=lambda x, y: x, domain=lambda: range(4)', 'tuples of 2 numbers; its first item is 0'),
    ('inputs=2, width=8, py=lambda x: x, domain=lambda: [(1, 2)]', 'py failed on the first input (1, 2): TypeError'),
    ('inputs=1, width=8, py=lambda x: x / 2, domain=lambda: range(4)', 'must return a whole number; on (0,) it returned 0.0'),
])
def test_a_broken_spec_gets_one_clear_line(tmp_path, fields, says):
    f = _spec_file(tmp_path, f'S = dict({fields})\n')
    with pytest.raises(SystemExit) as e:
        core.load_spec(f + ':S')
    assert says in str(e.value) and '\n' not in str(e.value)


def test_a_wrong_name_or_file(tmp_path):
    f = _spec_file(tmp_path, 'S = dict(inputs=1, width=8, py=lambda x: x, domain=lambda: range(4))\n')
    for name, says in ((f + ':T', 'has no T; it has S'), (f, 'which spec of that file?'), ('nofile.py:S', 'no such file'), ('d99', 'santa specs')):
        with pytest.raises(SystemExit) as e:
            core.load_spec(name)
        assert says in str(e.value)


def test_the_readme_example_is_what_santa_prints(tmp_path):
    import os, re, subprocess, sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    readme = open(os.path.join(root, 'README.md'), encoding='utf-8').read()
    _spec_file(tmp_path, re.search(r'```python\n(LOW0.*?)```', readme, re.S).group(1))
    cmd, shown = re.search(r'```text\n\$ santa (search mine\.py:LOW0[^\n]*)\n(.*?)```', readme, re.S).groups()
    r = subprocess.run([sys.executable, '-m', 'santa', *cmd.split()], cwd=tmp_path, env=dict(os.environ, PYTHONPATH=root), capture_output=True, text=True, timeout=120)
    clean = lambda t: re.sub(r'\d+ examples, [\d.]+ s', '', t).split()
    assert r.returncode == 0 and [l for l in clean(r.stdout)][:20] == clean(shown)[:20] and 'shortest: 2 instruction(s)' in r.stdout and 'shortest: 2' in shown



def test_a_mistyped_operation():
    with pytest.raises(SystemExit) as e:
        core.ops_of('scalar,ternlgo')
    assert 'did you mean ternlog' in str(e.value)
