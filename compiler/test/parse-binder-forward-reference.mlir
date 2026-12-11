// A forward reference outside a sum, resolved by MLIR's parser to a definition inside the sum's body, then a failure
// after the body (a malformed type) or inside it (a malformed op): the body's definitions lose their uses before the
// body goes, so the parse fails with its diagnostic. Without that, the assertion build aborts ("operation destroyed
// but still has uses") and the release build leaves a dangling use.
// RUN: not marble-opt %s -split-input-file 2>&1 | FileCheck %s

!m = !marble.matrix<["2"], ["2"]>
marble.program "L >= 1" {
  marble.yield %7 : !m
  %2 = marble.sum "y" : !marble.shape<["L"]> {
    %7 = marble.sum "d" : !marble.shape<["4"]> {
    } : !m
  } : !mnosuch
}
// CHECK: error: undefined symbol alias id 'mnosuch'

// -----

!m = !marble.matrix<["2"], ["2"]>
marble.program "L >= 1" {
  marble.yield %7 : !m
  %2 = marble.dsum "y" : !marble.shape<["L"]> {
    %7 = marble.sum "d" : !marble.shape<["4"]> {
    } : !m
    %8 = marble.nosuch
  } : !m
}
// CHECK: error: custom op 'marble.nosuch' is unknown
