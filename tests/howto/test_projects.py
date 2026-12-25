# AI-assisted (Claude), human review required.
"""How to keep records and drive whole projects. `santa help projects` lists the commands."""
import json


def test_keep_an_answer_and_ask_later_if_it_still_holds(santa):
    spec = "LOW1 = dict(inputs=1, width=8, py=lambda x: x & -x{}, domain=lambda: range(256))\n"
    santa.file('mine.py', spec.format(''))
    santa('search mine.py:LOW1 --ops scalar --max-len 2 --record low1.json')
    assert json.loads(santa.read('low1.json'))['answer']['length'] == 2
    assert 'santa.result/1' in santa('record show low1.json')

