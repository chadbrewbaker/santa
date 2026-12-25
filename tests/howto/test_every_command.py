# AI-assisted (Claude), human review required.
"""The how-to tests are the manual, so none may be missing: every command of a class is run in that class's file."""
import os
import re

import pytest

from santa import art, cli

HERE = os.path.dirname(os.path.abspath(__file__))


def shown(topic):
    text = open(os.path.join(HERE, f'test_{topic}.py'), encoding='utf-8').read()
    return set(re.findall(r"""santa\(f?r?(?:"|')([\w-]+)""", text))


@pytest.mark.parametrize('topic', art.CLASSES)
def test_every_command_of_a_class_is_shown(topic):
    commands = {c for c, _ in dict(cli.GROUPS)[art.CLASSES[topic][0]]}
    assert not commands - shown(topic), f'no example in tests/howto/test_{topic}.py'

