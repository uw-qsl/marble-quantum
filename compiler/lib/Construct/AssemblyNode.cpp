// The assembly's header read for a product selection composes (AssemblyNode.h).

#include "Construct/AssemblyNode.h"

#include "Construct/AssemblyConstruction.h"
#include "Construct/SelectedNode.h"
#include "Construct/StepList.h"
#include "marble/Support/Check.h"

namespace marble::construct {
namespace {

namespace typed = marble::declaration;
using Header = typed::Assembly;
using typed::detail::Operation;

Header::FromSelection pieceOf(unsigned factors, unsigned middle) {
  Header::FromSelection piece{.left = {}, .middle = middle, .right = {}};
  for (unsigned factor = 0; factor < factors; ++factor) {
    if (factor != middle) {
      (factor < middle ? piece.left : piece.right).push_back(factor);
    }
  }
  return piece;
}

mlir::LogicalResult declined(const MatchContext &cx) {
  return cx.reportInternalError("assembly", "The assembly's header declined the product selection made for it");
}

} // namespace

mlir::FailureOr<std::vector<unsigned>> assemblyOrder(MatchContext &cx, MatrixType type, unsigned factors,
                                                     unsigned middle) {
  const normalize::Term product{.kind = normalize::Kind::matmul, .type = type};
  const normalize::Env environment;
  std::vector<unsigned> order;
  MARBLE_CHECK_OK(declaration::readSelected<Header>(
      cx, product, environment, pieceOf(factors, middle), std::vector<std::optional<math::XId>>(factors),
      [&](const declaration::SelectedAnswer<Header> &answer) -> mlir::LogicalResult {
        const auto fault = [&](std::string_view what) { return cx.reportInternalError(answer.name, what); };
        const auto circuit = typed::detail::RegisterTermAccess::circuit(answer.header.circuit(answer.prepared));
        MARBLE_CHECK_OK(answer.checked());
        const auto &terms = answer.reading.terms;
        const auto *root = terms.find(typed::detail::Access::id(circuit));
        if (root == nullptr || root->operation != Operation::circuitOf || terms.operands(*root).size() != 2)
          return fault("circuit() of a product selection composes is circuit_of(the product, the input register)");
        const auto *qubits = terms.find(terms.operands(*root)[1]);
        const auto *side =
            qubits != nullptr && qubits->operation == Operation::qubits && terms.operands(*qubits).size() == 1
                ? terms.find(terms.operands(*qubits).front())
                : nullptr;
        if (side == nullptr || side->operation != Operation::column)
          return fault("The product's circuit acts on column.qubits(), the whole input register");
        // the product's leaves from the left: each a part selection chose
        std::vector<bool> named(factors, false);
        llvm::SmallVector<typed::detail::NodeId, 8> waiting{terms.operands(*root)[0]};
        while (!waiting.empty()) {
          const auto term = waiting.pop_back_val();
          const auto *node = terms.find(term);
          if (node != nullptr && node->operation == Operation::multiply && terms.operands(*node).size() == 2) {
            waiting.push_back(terms.operands(*node)[1]);
            waiting.push_back(terms.operands(*node)[0]);
            continue;
          }
          const declaration::FoundValue *found = answer.reading.found_of(term);
          const auto *part = found != nullptr ? found->as<steps::NodePart>() : nullptr;
          if (part == nullptr || part->index >= factors || named[part->index])
            return fault("The product multiplies the parts selection chose, each once");
          named[part->index] = true;
          order.push_back(part->index);
        }
        if (order.size() != factors)
          return fault("The product multiplies every part selection chose");
        return mlir::success();
      },
      [&] { return declined(cx); }));
  return order;
}

mlir::FailureOr<math::XId> assemblySubnormalization(MatchContext &cx, MatrixType type, unsigned middle,
                                                    llvm::ArrayRef<math::XId> alphas) {
  const normalize::Term product{.kind = normalize::Kind::matmul, .type = type};
  const normalize::Env environment;
  std::optional<math::XId> out;
  MARBLE_CHECK_OK(declaration::readSelected<Header>(
      cx, product, environment, pieceOf(static_cast<unsigned>(alphas.size()), middle),
      std::vector<std::optional<math::XId>>(alphas.begin(), alphas.end()),
      [&](const declaration::SelectedAnswer<Header> &answer) -> mlir::LogicalResult {
        MARBLE_CHECK(alpha, declaration::subnormalizationOf(answer));
        out = *alpha;
        return mlir::success();
      },
      [&] { return declined(cx); }));
  return *out;
}

} // namespace marble::construct
