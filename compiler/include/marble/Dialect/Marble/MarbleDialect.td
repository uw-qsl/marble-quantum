#ifndef MARBLE_DIALECT_MARBLE_MARBLEDIALECT_TD
#define MARBLE_DIALECT_MARBLE_MARBLEDIALECT_TD

include "mlir/IR/OpBase.td"

def Marble_Dialect : Dialect {
  let name = "marble";
  let summary = "MARBLE's programs as matrix terms over formulas, and marble_math's values";
  let description = [{
    Programs: marble.program with its consts and tables, and matrix terms (comprehensions, +, @,
    ⊗, Σ, ⊕, scaling, † and ᵀ) whose types are shapes of sizes and whose entries are formulas, stored as written.
    marble_math's values (#marble.int, #marble.rat, #marble.poly) remain for tests of the library. Registered only
    through a DialectRegistry (marble::registerMarbleDialect).
  }];
  let cppNamespace = "::marble";
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
  let extraClassDeclaration = [{
    // The dialect as `context` has loaded it: wherever one of its operations, attributes or types is.
    static MarbleDialect &of(::mlir::MLIRContext *context) { return *context->getLoadedDialect<MarbleDialect>(); }

    // marble_math's Context for this MLIR context, made on the program's domain at its first use,
    // which freezes the domain. It is single-threaded, so MLIR's multithreading stays off wherever this dialect is
    // loaded.
    ::marble::math::Context &math();

    // The program's domain: the Context is made on it, so it is set once, before any
    // attribute is read, and never changes. Failure once the Context exists.
    ::mlir::LogicalResult setDomain(const ::marble::math::Domain &domain);

    // The compilation's budget, which the Context charges every operation to (marble_math's default unless set): set
    // before the Context is made, as the domain is. Failure once the Context exists.
    ::mlir::LogicalResult setBudget(const ::marble::math::Budget &budget);
    [[nodiscard]] const ::marble::math::Budget &getBudget() const { return budget; }

    // Claims this MLIR context for a compilation (compile::compileCircuits); failure for a second one. One compilation
    // a context: its Contexts' meter is the compilation's one budget (math::Context), and what a first compilation
    // spent and memoized would decide what a second one is allowed and selects.
    ::mlir::LogicalResult claimCompilation() { return ::mlir::success(!std::exchange(compiled, true)); }

    // Reads an attribute's text through the text form, on the program's domain. Freezes the domain.
    std::expected<::marble::math::PolyId, ::marble::math::Error> read(::llvm::StringRef text);

    // The formulas of every formula attribute and shape of this MLIR context, stored as written: reading one needs no
    // domain.
    ::marble::math::Formulas &formulas() { return formulaArena; }
    [[nodiscard]] const ::marble::math::Formulas &formulas() const { return formulaArena; }

    // A formula's text under the compilation's budget, wherever the dialect prints one (an attribute, a type, a
    // diagnostic): past its text budget, the marker that no reader takes.
    [[nodiscard]] std::string text(::marble::math::ExprId e) const {
      return ::marble::math::text(formulaArena, e, budget);
    }

    // The Context that answers the verifier's questions about a program's formulas on the domain its text gives
    // (canonical sizes, signs), one per domain text, sharing the compilation's meter (math()). It holds no table or
    // const, so one program's tables never answer for another program on the same domain: a pass's queries answer in
    // a Context of the program's own, holding its tables and consts (Queries::of). The domain's error when the text
    // is malformed.
    std::expected<::marble::math::Context *, ::marble::math::Error> contextFor(::llvm::StringRef domain);

    // The exact expressions of this MLIR context: the circuits' angles, and costs
    // in the parameters. A compilation's own arena while one is set (setExact: its costs read the program's Context,
    // and the circuits it writes print their angles from it); otherwise this context's, on math()'s Context, made at
    // its first use.
    ::marble::math::ExactExprs &exact() {
      if (exactOverride != nullptr) {
        return *exactOverride;
      }
      if (!exactArena.has_value()) {
        exactArena.emplace(math(), formulaArena);
      }
      return *exactArena;
    }
    // Sets the compilation's arena, or with nullptr unsets it; the previous one.
    ::marble::math::ExactExprs *setExact(::marble::math::ExactExprs *arena) {
      return std::exchange(exactOverride, arena);
    }

    // What the verifiers have visited in this MLIR context: each operation the program's walk over its terms takes up
    // (on entering it, and a binder again on leaving it), each operation read to find a term's program, each formula
    // node read, and what reading the program's domain and fixed sizes visited (math::Domain::parse). A count of work,
    // the same in every run and on every platform, which tests hold to the bounds (NestedVerifyTest.cpp,
    // CompileEntryTest.cpp); nothing decides by it. The sizes the verifiers compare are marble_math's work, which its
    // meter counts.
    [[nodiscard]] std::uint64_t verificationVisits() const { return visitsOfVerification; }
    void countVerificationVisits(std::uint64_t visits) { visitsOfVerification += visits; }

   private:
    void registerAttributes();
    void registerTypes();

    ::marble::math::Formulas formulaArena;
    std::optional<::marble::math::Context> mathContext; // one domain per Context: made on setDomain or first use
    ::marble::math::Budget budget;
    bool compiled = false; // claimCompilation

    // The verifier's Contexts by domain text, after mathContext, whose meter they share; a node's never moves.
    std::map<std::string, ::marble::math::Context, std::less<>> domainContexts;
    std::optional<::marble::math::ExactExprs> exactArena; // after mathContext, which it reads
    ::marble::math::ExactExprs *exactOverride = nullptr;
    std::uint64_t visitsOfVerification = 0; // verificationVisits

   public:
  }];
}

class Marble_Op<string mnemonic, list<Trait> traits = []> : Op<Marble_Dialect, mnemonic, traits>;

#endif  // MARBLE_DIALECT_MARBLE_MARBLEDIALECT_TD
