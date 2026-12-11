#pragma once

// How a step of the exact denotation (ExactEval.h) asks for a node's value: a request (ChildRequest,
// TraversalFrame.h). A leaf's value (a literal, a parameter, a variable) is known at once and no frame is made; any
// other node's is its step's, visited on the evaluation's one explicit stack, and converted where the call returned
// before. A reader of digits (index, integer) is answered while its step's frame lives (openIndexStep's readsDigits),
// as it was while the call ran, and no longer once the frame ends, however it ends.

#include <functional>
#include <optional>
#include <utility>

#include "marble/math/ExactEval.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {

inline auto Denoter::openIndex(ExprId e, Frame &frame) {
  return ChildRequest{.known = leafIndex(e, frame),
                      .make = [this, e, &frame] { return openIndexStep(e, frame, false); },
                      .take = std::identity{}};
}

inline auto Denoter::openInteger(ExprId e, Frame &frame) {
  std::optional<std::expected<OpenInteger, Error>> known;
  if (std::optional<std::expected<OpenIndex, Error>> leaf = leafIndex(e, frame)) {
    known = oneInteger(*std::move(leaf));
  }
  return ChildRequest{.known = std::move(known),
                      .make = [this, e, &frame] { return openIndexStep(e, frame, false); },
                      .take = &Denoter::oneInteger};
}

inline auto Denoter::integerUnlessKnown(ExprId e, Frame &frame, std::optional<std::expected<Integer, Error>> known) {
  return ChildRequest{.known = std::move(known),
                      .make = [this, e, &frame] { return openIndexStep(e, frame, true); },
                      .take = [](std::expected<OpenIndex, Error> value) -> std::expected<Integer, Error> {
                        MARBLE_TRY(one, oneInteger(std::move(value)));
                        return digitsOf(one);
                      }};
}

inline auto Denoter::integer(ExprId e, Frame &frame) {
  std::optional<std::expected<Integer, Error>> known;
  if (std::optional<std::expected<OpenIndex, Error>> leaf = leafIndex(e, frame)) {
    known = oneInteger(*std::move(leaf)).and_then([](const OpenInteger &one) { return digitsOf(one); });
  }
  return integerUnlessKnown(e, frame, std::move(known));
}

inline auto Denoter::digitsOrRead(const OpenInteger &value, ExprId e, Frame &frame) {
  if (const Integer *digits = value.written()) {
    return integerUnlessKnown(e, frame, std::expected<Integer, Error>(*digits));
  }
  return integer(e, frame);
}

inline auto Denoter::index(ExprId e, Frame &frame) {
  const auto digits = [](std::expected<OpenIndex, Error> value) -> std::expected<IndexValue, Error> {
    MARBLE_TRY(open, std::move(value));
    IndexValue out;
    out.reserve(open.size());
    for (const OpenInteger &component : open) {
      MARBLE_TRY(written, digitsOf(component));
      out.push_back(written);
    }
    return out;
  };
  std::optional<std::expected<IndexValue, Error>> known;
  if (std::optional<std::expected<OpenIndex, Error>> leaf = leafIndex(e, frame)) {
    known = digits(*std::move(leaf));
  }
  return ChildRequest{
      .known = std::move(known), .make = [this, e, &frame] { return openIndexStep(e, frame, true); }, .take = digits};
}

inline auto Denoter::scalar(ExprId e, Frame &frame) {
  return ChildRequest{.known = leafScalar(e, frame),
                      .make = [this, e, &frame] { return scalarStep(e, frame); },
                      .take = std::identity{}};
}

inline auto Denoter::indexAsValue(ExprId e, Frame &frame) {
  const auto asValue = [this](std::expected<OpenIndex, Error> value) -> std::expected<XId, Error> {
    MARBLE_TRY(one, oneInteger(std::move(value)));
    return OpenIntegers(exprs_).expression(one);
  };
  std::optional<std::expected<XId, Error>> known;
  if (std::optional<std::expected<OpenIndex, Error>> leaf = leafIndex(e, frame)) {
    known = asValue(*std::move(leaf));
  }
  return ChildRequest{
      .known = std::move(known), .make = [this, e, &frame] { return openIndexStep(e, frame, false); }, .take = asValue};
}

} // namespace marble::math
