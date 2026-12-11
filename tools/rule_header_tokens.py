"""Token positions used by the rule-header allow-list."""

import re


def delimiter_ends(body, delimiters='{}'):
    ends = {}
    opens = []
    for position, char in enumerate(body):
        if char == delimiters[0]:
            opens.append(position)
        elif char == delimiters[1] and opens:
            ends[opens.pop()] = position
    return ends


CALL_NAME = re.compile(r'\b((?:[a-zA-Z_]\w*\s*::\s*)*[a-zA-Z_]\w*)\s*')
ARGUMENT_LIST = re.compile(r'\s*\(')


def call_sites(body):
    groups = delimiter_ends(body, '()') | delimiter_ends(body, '[]') | delimiter_ends(body, '{}')
    angles = {}
    opens = []
    enclosing = []
    for position, character in enumerate(body):
        if enclosing and position == enclosing[-1]:
            while opens and opens[-1][1] == len(enclosing):
                opens.pop()
            enclosing.pop()
        if position in groups:
            enclosing.append(groups[position])
        if character == '<':
            opens.append((position, len(enclosing)))
        elif character == '>' and opens and opens[-1][1] == len(enclosing):
            angles[opens.pop()[0]] = position

    for name in CALL_NAME.finditer(body):
        template = name.end()
        end = angles[template] + 1 if template in angles else template
        if arguments := ARGUMENT_LIST.match(body, end):
            angle_span = (template, angles[template]) if template in angles else None
            yield re.sub(r'\s+', '', name[1]), name.start(), arguments.end() - 1, angle_span


REFERENCE = re.compile(r'\b(?:this\s*->\s*)?([a-zA-Z_]\w*)\b')
COMPARISON_OPERATOR = re.compile(r'==|!=|<=|>=|(?<!<)<(?!<)|(?<!>)>(?!>)')
RANGE = re.compile(r'\s*\.\s*range\s*\(\s*\)')
COMMA = re.compile(',')
VIEW_SIZE = re.compile(r'\s*\.\s*size\s*\(\s*\)')
SHAPE_VIEWS = {'rows_of', 'columns_of'}
PART_READINGS = {'reads', 'reads_only', 'does_not_read'}


def references(body):
    previous = 0
    for reference in REFERENCE.finditer(body):
        separator = body[previous:reference.start()].rstrip()
        if not separator.endswith(('.', '::', '->')):
            yield reference
        previous = reference.end()


def arguments(body, start, stop, delimiters, separator):
    first = start
    while start < stop:
        if start in delimiters:
            start = delimiters[start] + 1
        elif match := separator.match(body, start):
            yield first, start
            first = start = match.end()
        else:
            start += 1
    yield first, stop


LIST_ENTRY = re.compile(r'\s*(?:[a-zA-Z_]\w*\s*::\s*)*([a-zA-Z_]\w*)\s*')


def listed_types(body):
    templates = delimiter_ends(body, '<>')
    pending = [(0, len(body))]
    while pending:
        start, stop = pending.pop()
        for first, last in arguments(body, start, stop, templates, COMMA):
            entry = LIST_ENTRY.match(body, first, last)
            if not entry:
                continue
            name = entry[1]
            if entry.end() == last:
                yield name
            elif (end := templates.get(entry.end())) is not None and not body[end + 1:last].strip():
                nested = (entry.end() + 1, end)
                if name == 'RuleList':
                    pending.append(nested)
                elif name in {'WithCases', 'WithReading', 'WithGuardedQuotients'}:
                    # Only the first argument is the registered rule.
                    pending.append(next(arguments(body, *nested, templates, COMMA)))


def deferred_references(body, placeholder_types):
    # These operations save named operands by address. An expression passed in
    # their place is evaluated before the call, so its reads still count.
    parentheses = delimiter_ends(body, '()')
    delimiters = parentheses | delimiter_ends(body, '{}') | delimiter_ends(body, '[]')
    calls = list(call_sites(body))
    delimiters.update(template for _, _, _, template in calls if template is not None)

    def without_parentheses(first, last):
        while first < last:
            if body[first].isspace():
                first += 1
            elif body[last - 1].isspace():
                last -= 1
            elif parentheses.get(first) == last - 1:
                first, last = first + 1, last - 1
            else:
                break
        return first, last

    def operands_of(opening, separator=COMMA):
        first, last = without_parentheses(opening + 1, parentheses[opening])
        return [without_parentheses(start, stop) for start, stop in arguments(body, first, last, delimiters, separator)]

    # A shape view is saved by parameter_free and may be read immediately by callers such as identity.
    captured_shapes = {span for name, _, opening, _ in calls
                       if name == 'parameter_free' and opening in parentheses for span in operands_of(opening)}

    for name, start, opening, _ in calls:
        if opening not in parentheses:
            continue
        if name == 'proves':
            operands = operands_of(opening, COMPARISON_OPERATOR)
            if len(operands) != 2:
                continue
        elif name in PART_READINGS or (
                name in SHAPE_VIEWS and (start, parentheses[opening] + 1) in captured_shapes):
            operands = operands_of(opening)
        else:
            continue
        captured = [REFERENCE.fullmatch(body, first, last) for first, last in operands]
        if name in PART_READINGS:
            first = captured[0]
            if len(captured) < 2 or not first or not placeholder_types.get(first[1], '').startswith('Each<'):
                continue
        for reference in captured:
            if reference:
                yield reference.start(1)

    # A named index's range size is a pattern with a deferred extent.
    for reference in references(body):
        if placeholder_types.get(reference[1]) == 'Index':
            if (view := RANGE.match(body, reference.end())) and VIEW_SIZE.match(body, view.end()):
                yield reference.start(1)


def eager_placeholder_reads(initializer, placeholder_types):
    deferred = set(deferred_references(initializer, placeholder_types))
    for reference in references(initializer):
        if reference.start(1) not in deferred and reference[1] in placeholder_types:
            yield reference[1]
