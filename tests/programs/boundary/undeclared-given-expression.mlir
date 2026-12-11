// Native requests may fix a size only for a parameter declared by this program.
!matrix = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1, M >= 1" attributes {given = "(absent) >= 4, 4 - absent >= 0"} {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !matrix
    marble.return %id : !matrix
  }
}
