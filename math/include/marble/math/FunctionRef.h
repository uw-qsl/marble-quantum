#pragma once

// FunctionRef<R(Args...)>: a non-owning, type-erased reference to a callable, like llvm::function_ref and
// absl::FunctionRef. It holds no RTTI-dependent state, so it crosses between the bindings (built with RTTI) and the
// library (built without). It must not outlive the callable it refers to.

#include <memory>
#include <type_traits>
#include <utility>

namespace marble::math {

template <class Signature> class FunctionRef;

template <class R, class... Args> class FunctionRef<R(Args...)> {
public:
  FunctionRef() = default;

  template <class F>
    requires(!std::is_same_v<std::remove_cvref_t<F>, FunctionRef> && std::is_invocable_r_v<R, F &, Args...>)
  FunctionRef(F &&callable) // NOLINT(google-explicit-constructor): a callable converts to a reference to it
      : object_(const_cast<void *>(static_cast<const void *>(std::addressof(callable)))),
        call_(&invoke<std::remove_reference_t<F>>) {}

  [[nodiscard]] bool empty() const { return call_ == nullptr; }

  R operator()(Args... args) const { return call_(object_, std::forward<Args>(args)...); }

private:
  template <class F> static R invoke(void *object, Args... args) {
    return (*static_cast<F *>(object))(std::forward<Args>(args)...);
  }

  void *object_ = nullptr;
  R (*call_)(void *, Args...) = nullptr;
};

} // namespace marble::math
