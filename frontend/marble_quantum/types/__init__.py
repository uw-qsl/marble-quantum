def only_item(items, expected: str):
    """Return the sole item or identify a broken internal precondition.

    Expansion nests reductions and groups lookup indices before checking.
    Their readers (and questions about one parameter) require exactly one item."""
    if len(items) != 1:
        raise RuntimeError(f'expected exactly one {expected}, got {len(items)}')
    return next(iter(items))
