"""ASCII art for `santa --help`, `santa help TOPIC` and `santa COMMAND --help`. AI-assisted (Claude), human review required.

Shown only on a terminal that is wide enough, so pipes, scripts and logs get plain text. SANTA_ART=0 turns it off, SANTA_ART=1 on everywhere.
What the drawings claim is true, and tests/test_art.py checks it.
"""
import os
import shutil
import sys

BANNER = r'''
     *            .               *              .            *
          _                                         .
    .    (_)        o      o      o        *                 .
        /===\      /=\    /=\    /=\     _____       *
       <(o.o)>    <o.o>  <o.o>  <o.o>   |__|__|
   \____{~~~}_____/|#|\__/|#|\__/|#|\___|__|__|___
    \                                             |
     |          S  A  N  T  A     2 0 2 6         |
      \__________________________________________/
     ______||____________________________||_________/
    (______________________________________________/
            every answer says how sure it is
'''

START = r'''
        *            ________________________________
    o        .      / / / / /  OPEN ALL NIGHT  \ \ \ \
   /=\             /__________________________________\
  /===\     ____    |  ____  |                        |
 <(o.o)>   |SPEC|   | |(@) | |   what it must do      |
  /|#|\[=] |____|   | |    | |          |             |
   d b       ||     | |   .| |          v             |
_____________||_____|_|____|_|__the_shortest_program__|___
'''

PROOFS = r'''
  ___________________                 ___________     .--------.
 ()__________________)    .------.   ()__________)    | KERNEL |
  | cases n with     |    | {*}  |    |          |    |--------|
  | | zero => ...    |===>|  {*} |===>| by omega |    |  /==\  |
  | | succ k => ...  |    |______|    |__________|    | (-.-)  |
 ()__________________)     ||  ||      same theorem   | {~~~}  |
                                                      |I check.|
'''

SEARCH = r'''
      1 step            2 steps           3 steps
     .-------.         .-------.         .-------.          o
    /\=======/\       /\=======/\       / a = x+1 \        /=\
    | \=====/ |       | \=====/ |       | b = ~x  |       /===\
    |  NONE   |       |  NONE   |       | a & b   |      <(o.o)>
    | /=====\ |       | /=====\ |       |         |   (*)-/|#|\
  __|/=======\|_______|/=======\|_______|  FOUND  |________d_b__
'''

CONSTANTS = r'''
          *     .     *     *     .     .     *     .    ____________
  ooO     |     |     |     |     |     |     |     |   |            |
 _  ||   _|_   _|_   _|_   _|_   _|_   _|_   _|_   _|_  |     x      |   ____
| |_||_ |1..| |0..| |1..| |1..| |0..| |0..| |1..| |0..| | 0x02040810 |=>|1011|
|_____|-|___|-|___|-|___|-|___|-|___|-|___|-|___|-|___|-|     204081 |  |0010|
 O o o   o o   o o   o o   o o   o o   o o   o o   o o  |____________|  |____|
'''

CHECKING = r'''
                         _____(o)_____
                        /      |      \
        o              /\      |      /\
       /=\            /  \     |     /  \           the same
      /===\          /____\    |    /____\          for every
     <(o.o)>        | x+y  |   |   |(x^y)+|         x and y
      /|#|\         |______|   |   |2(x&y)|
       d b           \____/   _|_   \____/
'''

MEASURING = r'''
                                              | FINISH |
     o                    o    ________       |[]    []|
    /=\   ---            /=\  | before |      |  []  []|     .--------.
   /===\    ---        _<o.o>_|________|__/   |[]  []  |     | FASTER |
  <(o.o)>             ------------------------|  []  []|     '--------'
   /|#|\                        o    _______  |[]    []|      slower
    d b  (12)          ---     /=\  | after | |  []  []|      undecided
                         ---  _<o.o>_|_______|_|[]__/  |
_______________________________________________|_______|__________________
'''

REWRITING = r'''
   | x y z w x y z w |                       | x x x x x x x x |
   |=================|          o            |=================|
   | x y z w x y z w |         /=\           | y y y y y y y y |
   |=================|        /===\          |=================|
   | x y z w x y z w |       <(o.o)>  ==>    | z z z z z z z z |
   |=================|      [x]|#|\          |=================|
   | x y z w x y z w |          d b          | w w w w w w w w |
   every x: 4 cache lines                    every x: 1 cache line
'''

GPU = r'''
                       31
               _______/  \_______
              9                  22
           __/ \__            __/  \__
          4       5         14        8
         / \     / \        / \      / \
        3   1   4   1      5   9    2   6
        o   o   o   o      o   o    o   o
       /=\ /=\ /=\ /=\    /=\ /=\  /=\ /=\      three rounds, not seven
'''

PROJECTS = r'''
    ___________
   |  spec     |                                       /|
   |___-=-_____|                      ________   _____ (o >==-
   |  grammar  |     o    o    o     |  JOB   | |a.out|| |
   |___-=-_____|    /=\  /=\  /=\    | QUEUE  | /~~~~~~~ |   "It runs on
   |  answer   |   <o.o><o.o><o.o>   |--------|<_ ~ ~ ~ ~/     unicorn."
   |___-=-_____|    [C]  [B]  [A] -> |  o.o   |  \~~~~~~/
   |  evidence |    d b  d b  d b    |        |    |  |
   |___-=-_____|                     |________|   _|_ |_
'''

CEGIS = r'''
    .----------------------------------------------.      must pass
    |  (x >> 1) + (y >> 1)       no: 1, 1 gives 0  |      | 1, 1 |
    |  nothing with 3 steps is left                |      | 0, 0 |
    |  (x & y) + ((x ^ y) >> 1)  yes: all 65,536   |      |======|
    '----------------------------------------------'      |inputs|
      a wrong guess leaves the input that broke it        |______|
'''

SAT = r'''
     try C in bunk 2           so C is in bunk 1          CERTIFICATE
    |      o        |         |    o     o    |          ()___________)
    |    <o.o>      |         |  <o.o> <o.o> !|           | not C2    |
   2|======C========|        2|====A=====B====|           | C1        |
    |    o     o    |  ====>  |       o       |  ====>    | not A1    |
    |  <o.o> <o.o> !|         |     <o.o>     |           | ...       |
   1|====A=====B====|        1|=======C=======|          ()_impossible)
'''

EGRAPH = r'''
              *                                     *
             / \                                   / \
            /   \                                 /   \
           /  +  \                               / + = *      a*(d+e)
          /_ / \ _\          same hook:         /_ /|\ _\     one
           / *   * \         keep both          / * + * \     multiply,
          /  |\ /|  \         ======>          /  |\|/|  \    not two
         /___d_a_e___\                        /___d_a_e___\
              |_|                                  |_|
'''

MEET = r'''
                               /\
     from this            /\  /  \    /\               to this
     0  1  2  3          /  \/    \  /  \              0  4  8 12
     4  5  6  7      ___/  ^    ^  \/  ^ \___          1  5  9 13
     8  9 10 11     /  ___________________   \         2  6 10 14
    12 13 14 15    /  | ext uzp1 ext uzp1 |   \        3  7 11 15
   _______________/___| -->  o/   \o  <-- |____\_________________
      two short tunnels are far less digging than one long one
'''

KNOWN = r'''
     any byte                                              always 3
    .--------.  ______  .--------.  ______  .--------.  ______  .--------.
    |????????|=>|& 15|=>|0000????|=>|+ 48|=>|0011????|=>|>> 4|=>|00000011|
    '--------'  '----'  '--------'  '----'  '--------'  '----'  '--------'
   (o)==(o)==(o)==(o)==(o)==(o)==(o)==(o)==(o)==(o)==(o)==(o)==(o)==(o)==(o)
'''

SCHEDULE = r'''
     longest first: 7 hours              the best plan: 6 hours
     0   1   2   3   4   5   6   7       0   1   2   3   4   5   6   7
     [====3=====][==2===][==2=:==]       [====3=====][====3=====]:
     [====3=====][==2===]     :          [==2===][==2===][==2===]:
                              :                                  :
                   no plan can beat 6 with 12 hours of work on 2 benches
'''

# the classes of santa/cli.py: a word for `santa help WORD`, its title there, its drawing
CLASSES = {'start': ('Start here', START),
           'searching': ('Searching for programs', SEARCH),
           'constants': ('Constants and bit tricks', CONSTANTS),
           'checking': ('Checking correctness', CHECKING),
           'measuring': ('Measuring and deciding', MEASURING),
           'projects': ('Projects and records', PROJECTS)}
# commands with an engine of their own to show
ENGINES = {'synth': CEGIS, 'search': CEGIS, 'shuffle': MEET, 'tnum': KNOWN}


def width(art):
    return max(len(l) for l in art.split('\n'))


def wanted(art, stream=None):
    """is this a terminal that has room for it?"""
    say = os.environ.get('SANTA_ART')
    if say is not None:
        return say not in ('', '0', 'no', 'off')
    s = stream or sys.stdout
    return bool(getattr(s, 'isatty', lambda: False)()) and os.environ.get('TERM') != 'dumb' and shutil.get_terminal_size().columns > width(art)


def show(art):
    if art and wanted(art):
        print(art.strip('\n') + '\n', flush=True)


def of_command(cmd):
    from . import cli
    if cmd in ENGINES:
        return ENGINES[cmd]
    titles = {t: a for t, a in CLASSES.values()}
    return next((titles.get(t) for t, cs in cli.GROUPS if cmd in [c for c, _ in cs]), None)
