#pragma once

// Lazy term streams: the terms of one node of the pool in decreasing exponent order, produced one at a time as a run
// asks for them (OrdinalTerms.cpp), so that a comparison reads only as far as the first difference.

#include <memory>
#include <vector>

#include "OrdinalImpl.h"

namespace marble::normalize {

// The terms of one node, produced one at a time as they are asked for; once the run is over, nothing more is produced.
class Source {
public:
  virtual ~Source() = default;
  // True where a production was cut short: the source is not to be used again.
  [[nodiscard]] bool dirty() const { return dirty_; }
  // The i-th term, made as far as needed; null at the end, or once the run is over.
  const Run::Term *at(Run &run, std::size_t i);

protected:
  Source() = default;
  explicit Source(const std::vector<Run::Term> &all) : ended_(true) {
    for (const Run::Term &t : all) {
      terms_.push_back(std::make_unique<Run::Term>(t));
    }
  }
  // The next term, exponents strictly decreasing and coefficients at least 1; false at the end.
  virtual bool produce(Run &run, Run::Term &out) = 0;

private:
  // Boxed, so a term handed out stays where it is while later ones are produced (X @ X reads one source twice), and a
  // source that has produced one term stays small.
  std::vector<std::unique_ptr<Run::Term>> terms_;
  bool ended_ = false;
  bool dirty_ = false;
};

// The source of a node's terms.
std::unique_ptr<Source> makeSource(const Ordinal::Node &n);

} // namespace marble::normalize
