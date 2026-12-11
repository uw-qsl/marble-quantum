// --marble-unfold under the budget of expanded trees: def h(e) = e + transpose(e)
// around 16 nested sums, as marble core prints it. Each sum is read both as itself and transposed, so each swapped
// sum holds a copy of both: 2^16 copies. Past the budget, unfold refuses at the deepest such sum, never truncates,
// before building anything.
// RUN: marble-opt %s --marble-unfold --verify-diagnostics

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.sum "k0" : !marble.shape<["2"]> {
      %1 = marble.sum "k1" : !marble.shape<["2"]> {
        %2 = marble.sum "k2" : !marble.shape<["2"]> {
          %3 = marble.sum "k3" : !marble.shape<["2"]> {
            %4 = marble.sum "k4" : !marble.shape<["2"]> {
              %5 = marble.sum "k5" : !marble.shape<["2"]> {
                %6 = marble.sum "k6" : !marble.shape<["2"]> {
                  %7 = marble.sum "k7" : !marble.shape<["2"]> {
                    %8 = marble.sum "k8" : !marble.shape<["2"]> {
                      %9 = marble.sum "k9" : !marble.shape<["2"]> {
                        %10 = marble.sum "k10" : !marble.shape<["2"]> {
                          %11 = marble.sum "k11" : !marble.shape<["2"]> {
                            %12 = marble.sum "k12" : !marble.shape<["2"]> {
                              %13 = marble.sum "k13" : !marble.shape<["2"]> {
                                %14 = marble.sum "k14" : !marble.shape<["2"]> {
                                  // expected-error@+1 {{'marble.sum' op is read in 2 of its forms (itself, transposed, conjugated, adjoint) under 15 binders, each of which holds a copy of each: the unfolded program has 262141 operations, more than the budget of expanded trees, 100000. Use --budget unfolded_program_size=262141. [out of a resource: unfolded_program_size: used 262141, allowed 100000]}}
                                  %15 = marble.sum "k15" : !marble.shape<["2"]> {
                                    %16 = marble.comp "i", "j" (#marble.scalar<"$i + $k0 + $k1 + $k2 + $k3 + $k4 + $k5 + $k6 + $k7 + $k8 + $k9 + $k10 + $k11 + $k12 + $k13 + $k14 + $k15 + im * $j">) : !m
                                    marble.yield %16 : !m
                                  } : !m
                                  %17 = marble.transpose %15 : !m -> !m
                                  %18 = marble.add %15, %17 : (!m, !m) -> !m
                                  marble.yield %18 : !m
                                } : !m
                                %19 = marble.transpose %14 : !m -> !m
                                %20 = marble.add %14, %19 : (!m, !m) -> !m
                                marble.yield %20 : !m
                              } : !m
                              %21 = marble.transpose %13 : !m -> !m
                              %22 = marble.add %13, %21 : (!m, !m) -> !m
                              marble.yield %22 : !m
                            } : !m
                            %23 = marble.transpose %12 : !m -> !m
                            %24 = marble.add %12, %23 : (!m, !m) -> !m
                            marble.yield %24 : !m
                          } : !m
                          %25 = marble.transpose %11 : !m -> !m
                          %26 = marble.add %11, %25 : (!m, !m) -> !m
                          marble.yield %26 : !m
                        } : !m
                        %27 = marble.transpose %10 : !m -> !m
                        %28 = marble.add %10, %27 : (!m, !m) -> !m
                        marble.yield %28 : !m
                      } : !m
                      %29 = marble.transpose %9 : !m -> !m
                      %30 = marble.add %9, %29 : (!m, !m) -> !m
                      marble.yield %30 : !m
                    } : !m
                    %31 = marble.transpose %8 : !m -> !m
                    %32 = marble.add %8, %31 : (!m, !m) -> !m
                    marble.yield %32 : !m
                  } : !m
                  %33 = marble.transpose %7 : !m -> !m
                  %34 = marble.add %7, %33 : (!m, !m) -> !m
                  marble.yield %34 : !m
                } : !m
                %35 = marble.transpose %6 : !m -> !m
                %36 = marble.add %6, %35 : (!m, !m) -> !m
                marble.yield %36 : !m
              } : !m
              %37 = marble.transpose %5 : !m -> !m
              %38 = marble.add %5, %37 : (!m, !m) -> !m
              marble.yield %38 : !m
            } : !m
            %39 = marble.transpose %4 : !m -> !m
            %40 = marble.add %4, %39 : (!m, !m) -> !m
            marble.yield %40 : !m
          } : !m
          %41 = marble.transpose %3 : !m -> !m
          %42 = marble.add %3, %41 : (!m, !m) -> !m
          marble.yield %42 : !m
        } : !m
        %43 = marble.transpose %2 : !m -> !m
        %44 = marble.add %2, %43 : (!m, !m) -> !m
        marble.yield %44 : !m
      } : !m
      %45 = marble.transpose %1 : !m -> !m
      %46 = marble.add %1, %45 : (!m, !m) -> !m
      marble.yield %46 : !m
    } : !m
    %47 = marble.transpose %0 : !m -> !m
    %48 = marble.add %0, %47 : (!m, !m) -> !m
    marble.return %48 : !m
  }
}
