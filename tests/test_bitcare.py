# AI-assisted (Claude), human review required.
from santa import bitcare as B

# A toy rule in one lane: "on" if both neighbours are on, "off" if both are off, else unchanged. Under the
# validity condition (a neighbour can't be both), the "& ~on2" in toOn is redundant: this is the shape of the
# rewrite bitcare found in Day 9's update kernel.
PROG = '''
inputs aOn aOff bOn bOff
valid not (aOn and aOff) and not (bOn and bOff)
on2 = and(aOn, bOn)
off2 = and(aOff, bOff)
toOn = andn(off2, on2)
out on2
out toOn
'''


def test_finds_the_redundant_andn():
    prog = B.parse(PROG)
    before = B.ops_count(B.live(prog, prog['stmts']))
    stmts, done = B.simplify(prog)
    assert before == 3 and B.ops_count(stmts) == 2
    assert any('drop the & ~on2' in d for d in done)


def test_keeps_a_needed_andn():
    # without the validity condition, on2 and off2 can both hold, so the andn is needed
    prog = B.parse(PROG.replace('valid not (aOn and aOff) and not (bOn and bOff)', 'valid True'))
    stmts, done = B.simplify(prog)
    assert B.ops_count(stmts) == 3 and not done


def test_care_set_lets_an_output_go_constant():
    prog = B.parse('inputs x y\nt = and(x, y)\nout t care (x == 0)\n')
    stmts, done = B.simplify(prog)
    assert B.ops_count(stmts) == 0 and any('t = 0' in d or 't = x' in d for d in done)


def test_points_respects_valid():
    prog = B.parse('inputs x y\nvalid x <= y\nout x\n')
    assert len(B.points(prog)) == 3
