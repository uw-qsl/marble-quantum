"""Write the compiler's knob table as Markdown for docs/REFUSALS.md."""

from marble_quantum._native.math import budget_knobs


def main():
    print('| Knob | Default | Largest value | Unit | When reached |')
    print('|---|---:|---:|---|---|')
    for name, default, maximum, unit, outcome in budget_knobs():
        print(f'| `{name}` | {default:,} | {maximum:,} | {unit} | {outcome} |')


if __name__ == '__main__':
    main()
