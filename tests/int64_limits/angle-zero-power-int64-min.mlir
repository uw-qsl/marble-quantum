// An angle attribute 0^(-2^63), which the front end never writes (its zero obligation refuses the .mb form): parsing
// it negates the exponent -2^63 in int64 (math/lib/ExactForms.cpp, ExactExprs::power).
!m = !marble.matrix<["1"], ["1"]>
module attributes {circuit.probe = #circuit.angle<"0^(-9223372036854775808)">} {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !m loc("<program>":1:1)
    marble.return %0 : !m loc("<program>":1:1)
  } loc("<program>":1:1)
} loc("<program>":1:1)
