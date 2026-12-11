// --marble-pieces classifies each comprehension of the result: a diagonal, a map or its
// mirror, or one reading its row and column through bare axes pass silently; one that index-map extraction could not
// take, for want of a known range, is a remark naming the part; the program is left as it is. (The error, for one that
// no failed side condition explains, would be a bug of normalization: no input reaches it.)
// RUN: marble-opt %s -split-input-file --marble-pieces -verify-diagnostics

// A diagonal.
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// Bare axes: a product of a function of the row and one of the column.
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"$i * $j">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A part whose range is known, so extraction applies and the comprehension is a piece.
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"($i + 1) * ($j + 1)">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A power of the row's index has a range whose width is not a size: extraction cannot take it, and the remark says so.
// expected-remark@+2 {{is none of the normal-form pieces: index-map extraction needs the range of 2 ^ $i, whose width is not a size}}
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"(2 ^ $i) * $j">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// The same on the column side.
// expected-remark@+2 {{is none of the normal-form pieces: index-map extraction needs the range of 2 ^ $j, whose width is not a size}}
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"$i * (2 ^ $j)">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}
