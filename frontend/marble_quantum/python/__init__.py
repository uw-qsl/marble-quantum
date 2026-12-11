"""MARBLE from Python: the `@marble.program` decorator.

A decorated function is read from its source, never run: its module is parsed once (Python's `ast`), and the
translator maps the function's syntax onto the surface AST that MARBLE's parser builds for .mb text (marble.syntax.ast),
which then goes through MARBLE's own expansion, type checking and compiler.

    names.py              the names a program writes: marble.Size, Integer, Number, Matrix, Library, require, ...
    exact.py              exact values outside a program: marble.sqrt(2) / 3, marble.pi, marble.i, ...
    exact_expressions.py  their marble_math side: exact expressions made, decided, and spelled as MARBLE expressions
    values.py             what `compile` accepts as an input's value, and the refusals of the rest
    source.py             a module's source, read once and indexed
    definitions.py        a function or a class found in it, a module's text kept from its run
    scopes.py             Python's scopes as a decorated function sees them
    signature.py          the inputs, their kinds and minima, read at decoration (defaults.py: their defaults)
    inputs.py             the values given to `compile` (value_forms.py: what each is; substitution.py: written where
                          its input is used)
    translate*.py         Python's syntax to the surface AST
    printer.py            the surface AST as Python (printer_programs.py: a program as a module; python_form.py: the
                          round trip's canonical form)
    program.py            the decorated program: compile, matrix, and the result
"""
