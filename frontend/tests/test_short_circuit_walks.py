"""A short-circuiting traversal requests siblings only as it reaches them."""
import pytest

from marble_quantum.syntax import ast
from marble_quantum.types import leaves, rtypes, size_order, size_tree
from helpers import LINEAR, peak_bytes, steps


CASES = ('tuple equality', 'register equality', 'subset', 'axes', 'generator order', 'size order', 'preorder walk')
RANGE = rtypes.Range(rtypes.Size.from_value(2))
OTHER_RANGE = rtypes.Range(rtypes.Size.from_value(3))
SUBSET = rtypes.Subset('x', RANGE, None)


def comparison(case, siblings, position):
    """Build the inputs before counting any of the traversal's work."""
    missing = None if position == 'equal' else 0 if position == 'first' else siblings - 1

    def place(usual, other):
        return tuple(other if k == missing else usual for k in range(siblings))

    if case == 'tuple equality':
        left = ast.Tuple(place(ast.Num(1), ast.Num(2)))
        right = ast.Tuple((ast.Num(1),) * siblings)
        return lambda: left == right, missing is None
    if case == 'register equality':
        left = rtypes.Product(place(RANGE, OTHER_RANGE))
        right = rtypes.Product((RANGE,) * siblings)
        return lambda: rtypes.types_equal(left, right), missing is None
    if case == 'subset':
        left = rtypes.Product(place(rtypes.UNIT, SUBSET))
        return lambda: rtypes.has_subset(left), missing is not None
    if case == 'preorder walk':
        target = ast.Num(2)
        left = ast.Tuple(place(ast.Num(1), target))
        return lambda: any(node is target for node in ast.walk(left)), missing is not None
    if case == 'axes':
        left = place((), rtypes.SCALAR)
        return lambda: leaves.no_axes(left), missing is None
    if case == 'generator order':
        left, right = place((1,), (0,)), tuple((1,) for _ in range(siblings))
        return lambda: size_order._compare_keys(left, right), 0 if missing is None else -1
    left = size_tree.Sum(place(size_tree.Symbol('b'), size_tree.Symbol('a')))
    right = size_tree.Sum((size_tree.Symbol('b'),) * siblings)
    return lambda: size_tree.compare(left, right), 0 if missing is None else -1


@pytest.mark.parametrize('case', CASES)
def test_first_child_only_costs_for_the_prefix_visited(case):
    def measure(width):
        run, expected = comparison(case, width, 'first')
        assert run() == expected
        return steps(run), peak_bytes(run)

    small, large = measure(512), measure(8192)
    assert large[0] < LINEAR * small[0], (small, large)
    assert large[1] < LINEAR * small[1], (small, large)


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('position', ['last', 'equal'])
def test_wide_walks_visit_later_children_with_linear_work(case, position):
    def measure(width):
        run, expected = comparison(case, width, position)
        assert run() == expected
        return steps(run)

    small, large = measure(512), measure(1024)
    assert small < large < LINEAR * small


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('position', ['first', 'last', 'equal'])
def test_deep_walks_preserve_visit_order_and_linear_work(case, position):
    def count(depth):
        early, late = position == 'first', position == 'last'
        if case == 'tuple equality':
            left, right = ast.Num(int(late)), ast.Num(0)
            for _ in range(depth):
                left, right = ast.Tuple((ast.Num(0), left)), ast.Tuple((ast.Num(0), right))
            left = ast.Tuple((ast.Num(int(early)), left))
            right = ast.Tuple((ast.Num(0), right))
            run, expected = lambda: left == right, position == 'equal'
        elif case == 'register equality':
            left, right = (OTHER_RANGE if late else RANGE), RANGE
            for _ in range(depth):
                left, right = rtypes.Product((RANGE, left)), rtypes.Product((RANGE, right))
            left = rtypes.Product(((OTHER_RANGE if early else RANGE), left))
            right = rtypes.Product((RANGE, right))
            run, expected = lambda: rtypes.types_equal(left, right), position == 'equal'
        elif case == 'subset':
            left = SUBSET if late else rtypes.UNIT
            for _ in range(depth):
                left = rtypes.Product((rtypes.UNIT, left))
            left = rtypes.Product(((SUBSET if early else rtypes.UNIT), left))
            run, expected = lambda: rtypes.has_subset(left), position != 'equal'
        elif case == 'preorder walk':
            ordinary, target = ast.Num(1), ast.Num(2)
            left = target if late else ordinary
            for _ in range(depth):
                left = ast.Tuple((ordinary, left))
            left = ast.Tuple(((target if early else ordinary), left))
            run = lambda: any(node is target for node in ast.walk(left))
            expected = position != 'equal'
        elif case == 'axes':
            left = rtypes.SCALAR if late else ()
            for _ in range(depth):
                left = (), left
            left = (rtypes.SCALAR if early else ()), left
            run, expected = lambda: leaves.no_axes(left), position == 'equal'
        elif case == 'generator order':
            left, right = int(late), 0
            for _ in range(depth):
                left, right = (0, left), (0, right)
            left, right = (int(early), left), (0, right)
            run, expected = lambda: size_order._compare_keys(left, right), int(position != 'equal')
        else:
            leaf = size_tree.Symbol('a')
            other = size_tree.Symbol('b')
            left, right = (other if late else leaf), leaf
            for _ in range(depth):
                left, right = size_tree.Sum((leaf, left)), size_tree.Sum((leaf, right))
            left = size_tree.Sum(((other if early else leaf), left))
            right = size_tree.Sum((leaf, right))
            run, expected = lambda: size_tree.compare(left, right), int(position != 'equal')
        assert run() == expected
        return steps(run)

    small, large = count(600), count(1200)
    assert large < LINEAR * small
    if position != 'first':
        assert large > small


def test_structural_orders_preserve_their_length_and_prefix_rules():
    assert size_order._compare_keys(((1,),), ((1, 0),)) == -1
    assert size_order._compare_keys(((2,),), ((1, 0),)) == 1
    assert size_order._compare_keys(((1, 0),), ((1,),)) == 1
    a, b = size_tree.Symbol('a'), size_tree.Symbol('b')
    assert size_tree.compare(size_tree.Sum((b,)), size_tree.Sum((a, b))) == -1
    assert not rtypes.types_equal(rtypes.Product((RANGE, RANGE)), rtypes.Product((RANGE, RANGE, RANGE)))
    assert ast.Tuple((ast.Num(0),)) != ast.Tuple((ast.Num(0), ast.Num(0)))
