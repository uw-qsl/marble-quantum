"""A compile report's σ₁ certificate at one size. Each size is certified on its own, so the report writes every field of
a frontier member's certificate (lo, hi, ratio, verdicts) as an array over the sizes, in the order of `targets`
(compiler/include/marble/compiler/Report.h, CertificateReport). `certificate_at` reads one size's back in the shape of
one certificate: lo and hi each {expression, rule, validFrom, at, decimal, ball} (lo with `also`, its other bounds
there, each {rule, decimal}), ratio {low, high}, verdicts {tight: {verdict, constant, witness, from}, bounded: {verdict,
witness}, tried}. When a budget stops certification, verdicts.stoppedBy lists its fields at that size. A tight proof
applies on the family from its thresholds; family_tight_claims reads those pairs."""
from __future__ import annotations

BOUND_FIELDS = ('expression', 'rule', 'validFrom', 'at', 'decimal', 'ball')


def certificate_at(member: dict, k: int, *, family_claims: list[dict] | None = None) -> dict:
    """The frontier member's certificate at the report's k-th size (its k-th target)."""
    def bound(b: dict, lower: bool) -> dict:
        out = {field: b[field][k] for field in BOUND_FIELDS}
        if lower:
            out['also'] = b['also'][k]
        return out
    tight, bounded = member['verdicts']['tight'], member['verdicts']['bounded']
    claim = {field: tight[field][k] for field in ('verdict', 'constant', 'witness', 'from')}
    if 'also' in tight:
        proofs = family_tight_claims(member) if family_claims is None else family_claims
        claim['also'] = [p for p in proofs if (p['constant'], p['from']) != (claim['constant'], claim['from'])]
    return {'lo': bound(member['lo'], True), 'hi': bound(member['hi'], False),
            'ratio': {'low': member['ratio']['low'][k], 'high': member['ratio']['high'][k]},
            'verdicts': {'tight': claim,
                         'bounded': {field: bounded[field][k] for field in ('verdict', 'witness')},
                         'tried': member['verdicts']['tried'][k],
                         **({'stoppedBy': member['verdicts']['stoppedBy'][k]}
                            if 'stoppedBy' in member['verdicts'] else {})}}


def family_tight_claims(member: dict) -> list[dict]:
    """Each distinct proof of α ≤ C·σ₁ for this realization, with the thresholds of that same proof.

    A target identifies where the proof was found. Its threshold restricts where it applies in the family.
    """
    tight = member['verdicts']['tight']
    proofs = {(constant, tuple(sorted(start.items())))
              for verdict, constant, start in zip(tight['verdict'], tight['constant'], tight['from'], strict=True)
              if verdict == 'yes'}
    proofs.update((proof['constant'], tuple(sorted(proof['from'].items())))
                  for row in tight.get('also', []) for proof in row)
    return [{'constant': constant, 'from': dict(start)} for constant, start in sorted(proofs)]
