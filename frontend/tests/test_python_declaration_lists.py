"""A program and each library class it uses declare into lists of their own, and a library sees only its own: a module's
function, list or range read in two lists is declared in each (never a declaration of one list read from another), and
a library's members keep their names from the start of its list (no helper or table takes one). Each case's matrix is
Python's, worked out by hand in its comment."""
import pytest

from python_programs import load

_G = '''
import marble_quantum as marble

w = [3, 4]
R = range(2)
square = lambda x: x * x


def g():
    return 3


def weight():
    return 5

{classes}

@marble.program
def p():
{body}
'''


def matrix_of(tmp_path, classes: str, body: str):
    p = load(tmp_path, _G.format(classes=classes, body=body)).p
    return [[x.value.rational() for x in row] for row in p.matrix()]


_MEMBER_G = '''
class B(marble.Library):
    def __init__(self, R):
        self.R = R

    def g(self):
        return 7

    def total(self):
        return 10 * g()
'''

_A_THEN_B = '''
class A(marble.Library):
    def __init__(self, R):
        self.R = R

    def total(self):
        return 10 * g()

class B(marble.Library):
    def __init__(self, R):
        self.R = R

    def g(self):
        return 7

    def total(self):
        return 100 * g()
'''

_READS = '''
class B(marble.Library):
    def __init__(self, R):
        self.R = R

    def total(self):
        return 10 * w[1] + square(2) + sum(1 for k in R)
'''

_WEIGHT = '''
class W(marble.Library):
    def __init__(self, R):
        self.R = R

    def weight(self):
        return 2

    def total(self):
        return {term}
'''


@pytest.mark.parametrize('classes, body, want', [
    # the body's g() is 3; the method's g() is the module's g, 3, never the member g (7): 3 + 30
    (_MEMBER_G, '    a = g()\n    b = B(range(2))\n    return [[(i == j) * (a + b.total()) for j in range(2)] '
                'for i in range(2)]', 33),
    # the same, the method's version declared first: 30 + 3
    (_MEMBER_G, '    b = B(range(2))\n    t = b.total()\n    a = g()\n    return [[(i == j) * (t + a) for j in range(2)] '
                'for i in range(2)]', 33),
    # A's g() and B's g() are both the module's 3: 30 + 300
    (_A_THEN_B, '    a = A(range(2))\n    b = B(range(2))\n    return [[(i == j) * (a.total() + b.total()) '
                'for j in range(2)] for i in range(2)]', 330),
    # a module list, lambda and range read in the body and in a method: 3 + 9 + 2 = 14, then 40 + 4 + 2 = 46
    (_READS, '    a = w[0] + square(3) + sum(1 for k in R)\n    b = B(range(2))\n'
             '    return [[(i == j) * (a + b.total()) for j in range(2)] for i in range(2)]', 60),
    # the module's weight() (5) and the member's self.weight() (2) in one method
    (_WEIGHT.format(term='10 * self.weight() + weight()'), '    q = W(range(2))\n'
     '    return [[(i == j) * q.total() for j in range(2)] for i in range(2)]', 25),
    (_WEIGHT.format(term='10 * weight() + self.weight()'), '    q = W(range(2))\n'
     '    return [[(i == j) * q.total() for j in range(2)] for i in range(2)]', 52),
    # the body reads the module's weight too: 5 + 25
    (_WEIGHT.format(term='10 * self.weight() + weight()'), '    q = W(range(2))\n    a = weight()\n'
     '    return [[(i == j) * (a + q.total()) for j in range(2)] for i in range(2)]', 30),
])
def test_a_module_object_read_in_two_declaration_lists_is_python_s_in_each(tmp_path, classes, body, want):
    assert matrix_of(tmp_path, classes, body) == [[want, 0], [0, want]]


def test_a_library_s_member_keeps_its_name_whatever_its_methods_declare(tmp_path):
    # the method reads the module's list w, declared in the class's list under a fresh name (the member `w` keeps its
    # own), and self.w() is the member: 9 + 10 * 4
    classes = '''
class T(marble.Library):
    def __init__(self, R):
        self.R = R

    def w(self):
        return 9

    def total(self):
        return self.w() + 10 * w[1]
'''
    assert matrix_of(tmp_path, classes, '    t = T(range(2))\n    return [[(i == j) * t.total() for j in range(2)] '
                                        'for i in range(2)]') == [[49, 0], [0, 49]]
