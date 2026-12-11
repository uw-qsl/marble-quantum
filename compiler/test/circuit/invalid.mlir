// The circuit dialect's verifier: a bit past its register, a qubit named twice, an AND of one control, a rotation
// without its angle, an angle that is no real constant, a circuit without its data output or not beginning with its input,
// a free of a persistent register, a use after a free, and a temporary never freed.
// RUN: marble-opt %s -split-input-file -verify-diagnostics

circuit.circuit @past_the_register {
  %x = circuit.input : !circuit.reg<2>
  // expected-error @+1 {{names bit 2 of a register of 2}}
  circuit.x %x[2] : !circuit.reg<2>
  circuit.output %x[0], %x[1] : !circuit.reg<2>, !circuit.reg<2>
}

// -----

circuit.circuit @twice {
  %x = circuit.input : !circuit.reg<2>
  // expected-error @+1 {{names one qubit twice}}
  circuit.x %x[0] ctrl(%x[0]) : !circuit.reg<2>, !circuit.reg<2>
  circuit.output %x[0], %x[1] : !circuit.reg<2>, !circuit.reg<2>
}

// -----

circuit.circuit @and_of_one {
  %x = circuit.input : !circuit.reg<2>
  %t = circuit.alloc temporary : !circuit.reg<1>
  // expected-error @+1 {{is an AND of two controls}}
  circuit.and %t[0] ctrl(%x[0]) : !circuit.reg<1>, !circuit.reg<2>
  circuit.output %x[0], %x[1] : !circuit.reg<2>, !circuit.reg<2>
}

// -----

circuit.circuit @no_angle {
  %x = circuit.input : !circuit.reg<1>
  // expected-error @+1 {{expected 'angle'}}
  circuit.ry %x[0] : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}

// -----

// A gate's angle is read as #circuit.angle reads it, a closed expression decided real.
circuit.circuit @imaginary_angle {
  %x = circuit.input : !circuit.reg<1>
  // expected-error @+1 {{an angle is a real constant, not I}}
  circuit.ry %x[0] angle "I" : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}

// -----

circuit.circuit @complex_angle {
  %x = circuit.input : !circuit.reg<1>
  // expected-error @+1 {{an angle is a real constant, not exp(2*pi*I*1/3) + sqrt(-2)}}
  circuit.rz %x[0] angle "exp(2*pi*I*1/3) + sqrt(-2)" : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}

// -----

circuit.circuit @logarithm_of_a_negative {
  %x = circuit.input : !circuit.reg<1>
  // expected-error @+1 {{an angle is a real constant, not log(-1)}}
  circuit.p %x[0] angle "log(-1)" : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}

// -----

circuit.circuit @arccos_past_one {
  %x = circuit.input : !circuit.reg<1>
  // expected-error @+1 {{an angle is a real constant, not arccos(2)}}
  circuit.ry %x[0] angle "arccos(2)" : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}

// -----

circuit.circuit @a_size_in_an_angle {
  %x = circuit.input : !circuit.reg<1>
  // expected-error @+1 {{an angle's text: expected ( in an exact expression}}
  circuit.ry %x[0] angle "N * pi" : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}

// -----

// expected-error @+1 {{has one data input and one data output, not 1 and 0}}
circuit.circuit @no_output {
  %x = circuit.input : !circuit.reg<1>
}

// -----

// The input first; a free takes a temporary, once, and nothing uses it after; every temporary is freed.
// expected-error @+1 {{begins with its data input}}
circuit.circuit @input_later {
  %a = circuit.alloc : !circuit.reg<1>
  circuit.x %a[0] : !circuit.reg<1>
  %x = circuit.input : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}

// -----

circuit.circuit @free_persistent {
  %x = circuit.input : !circuit.reg<1>
  %a = circuit.alloc : !circuit.reg<1>
  // expected-error @+1 {{frees a register that is not a temporary}}
  circuit.free %a : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}

// -----

circuit.circuit @use_after_free {
  %x = circuit.input : !circuit.reg<1>
  %t = circuit.alloc temporary : !circuit.reg<1>
  circuit.free %t : !circuit.reg<1>
  // expected-error @+1 {{uses a register after it is freed}}
  circuit.x %t[0] : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}

// -----

circuit.circuit @free_twice {
  %x = circuit.input : !circuit.reg<1>
  %t = circuit.alloc temporary : !circuit.reg<1>
  circuit.free %t : !circuit.reg<1>
  // expected-error @+1 {{uses a register after it is freed}}
  circuit.free %t : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}

// -----

circuit.circuit @never_freed {
  %x = circuit.input : !circuit.reg<1>
  // expected-error @+1 {{allocates a temporary that is never freed}}
  %t = circuit.alloc temporary : !circuit.reg<1>
  circuit.output %x[0] : !circuit.reg<1>
}
