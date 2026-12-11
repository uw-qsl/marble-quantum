#pragma once

#include <cassert>
#include <concepts>
#include <coroutine>
#include <cstdint>
#include <exception>
#include <functional>
#include <new>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "marble/math/FunctionRef.h"
#include "marble/math/TraversalStack.h"
#include "marble/math/TraversalStorage.h"

namespace marble {
namespace traversal_detail {

enum class ChildAction : std::uint8_t { start, discard };

// Each suspended coroutine leaves the driver a request to create its next child.
struct SuspendedFrame {
  std::coroutine_handle<> handle;
  SuspendedFrame *parent = nullptr;
  math::FunctionRef<SuspendedFrame *(ChildAction)> child;
};

class FrameDriver {
public:
  explicit FrameDriver(SuspendedFrame &root) : current_(&root) {}
  FrameDriver(const FrameDriver &) = delete;
  FrameDriver &operator=(const FrameDriver &) = delete;

  ~FrameDriver() {
    // On a factory exception, each suspended parent still owns its child.
    // Release that ownership from the deepest active frame toward the root.
    while (current_ && current_->parent) {
      current_ = current_->parent;
      current_->child(ChildAction::discard);
    }
  }

  void visit() {
    while (current_) {
      current_->handle.resume();
      if (current_->handle.done()) {
        current_ = current_->parent;
      } else {
        auto *child = current_->child(ChildAction::start);
        child->parent = current_;
        current_ = child;
      }
    }
  }

private:
  SuspendedFrame *current_;
};

template <class Make> struct RequestedFrame {
  Make make;
  std::optional<decltype(make())> frame;

  [[nodiscard]] bool await_ready() const noexcept { return false; }
  template <class Promise> void await_suspend(std::coroutine_handle<Promise> parent) { parent.promise().child = *this; }
  SuspendedFrame *operator()(ChildAction action) {
    if (action == ChildAction::discard) {
      frame.reset();
      return nullptr;
    }
    return &frame.emplace(make()).state();
  }
  auto await_resume() {
    auto completed = std::exchange(frame, std::nullopt);
    assert(completed.has_value());
    return completed->answer();
  }
};

// The awaiter of a ChildRequest: it does not suspend where the answer is known.
template <class Answer, class Make, class Take> struct KnownOrRequestedFrame {
  std::optional<Answer> known;
  RequestedFrame<Make> requested;
  Take take;

  [[nodiscard]] bool await_ready() const noexcept { return known.has_value(); }
  template <class Promise> void await_suspend(std::coroutine_handle<Promise> parent) {
    requested.await_suspend(parent);
  }
  Answer await_resume() { return known.has_value() ? *std::move(known) : take(requested.await_resume()); }
};

} // namespace traversal_detail

// A request for a child's answer that may be known without a frame: a leaf's value, a memo's hit. Awaited, a known
// answer is returned at once and no frame is made; otherwise `make` makes the child's frame, which the driver visits as
// any other, and `take` makes the caller's answer of the child's where the call returned before (a conversion, a cache
// that keeps it, the end of a scope the child ran in). Example: `co_await ChildRequest{.known = leafValue(e),
// .make = [this, e] { return valueStep(e); }, .take = std::identity{}}`.
template <class Answer, class Make, class Take> struct ChildRequest {
  std::optional<Answer> known;
  Make make;
  Take take;
};

// A request's answer outside a traversal: the known one, or its child's, run as a traversal of its own.
template <class Answer, class Make, class Take> Answer answerOf(ChildRequest<Answer, Make, Take> request) {
  if (request.known.has_value()) {
    return *std::move(request.known);
  }
  return request.take(std::invoke_result_t<Make &>::run(std::move(request.make)));
}

// A walker can request another visit by input, or a child frame with its own result type.
// Its driver creates and resumes each frame after the parent has suspended.
template <class Request, class Answer> class TraversalFrame {
public:
  struct promise_type : traversal_detail::SuspendedFrame {
    promise_type() = default;
    static void *operator new(std::size_t bytes) {
      return traversal_detail::FrameStorage::allocate(bytes, alignof(promise_type));
    }
    static void *operator new(std::size_t bytes, std::align_val_t alignment) {
      return traversal_detail::FrameStorage::allocate(bytes, static_cast<std::size_t>(alignment));
    }
    static void operator delete(void *frame, std::size_t) noexcept { traversal_detail::FrameStorage::release(frame); }

    TraversalFrame get_return_object() {
      const auto self = std::coroutine_handle<promise_type>::from_promise(*this);
      handle = self;
      return TraversalFrame(self);
    }
    [[nodiscard]] std::suspend_always initial_suspend() const noexcept { return {}; }
    [[nodiscard]] std::suspend_always final_suspend() const noexcept { return {}; }

    template <class Make>
      requires std::invocable<Make &>
    auto await_transform(Make &&make) {
      return traversal_detail::RequestedFrame<std::decay_t<Make>>{.make = std::forward<Make>(make)};
    }
    template <class Known, class Make, class Take> auto await_transform(ChildRequest<Known, Make, Take> &&request) {
      return traversal_detail::KnownOrRequestedFrame<Known, Make, Take>{
          .known = std::move(request.known),
          .requested = {.make = std::move(request.make), .frame = std::nullopt},
          .take = std::move(request.take)};
    }
    // Own the request until the child finishes borrowing from it. Made in place, the awaiter moves the request once.
    auto await_transform(Request request) {
      return traversal_detail::RequestedFrame{.make = [this, request = std::move(request)]() mutable {
        auto frame = step(std::move(request));
        frame.state().step = step;
        return frame;
      }};
    }
    void return_value(Answer answer) { result.emplace(std::move(answer)); }
    void unhandled_exception() { exception = std::current_exception(); }

    // A reference-taking step can use this request until the child finishes.
    math::FunctionRef<TraversalFrame(Request &&)> step;
    std::optional<Answer> result;
    std::exception_ptr exception;
  };

  TraversalFrame(TraversalFrame &&other) noexcept : handle_(std::exchange(other.handle_, {})) {}
  TraversalFrame &operator=(TraversalFrame &&) = delete;
  ~TraversalFrame() {
    if (handle_) {
      handle_.destroy();
    }
  }
  promise_type &state() { return handle_.promise(); }
  Answer answer() {
    if (state().exception) {
      std::rethrow_exception(state().exception);
    }
    auto &result = state().result;
    assert(result.has_value());
    return *std::move(result);
  }

  template <class Step> static Answer run(Request root, Step &&step) {
    return run([&] {
      auto frame = step(std::move(root));
      frame.state().step = step;
      return frame;
    });
  }
  template <class Make> static Answer run(Make &&make) {
    return traversal_detail::FrameStorage::run([&] {
      auto root = std::forward<Make>(make)();
      traversal_detail::FrameDriver(root.state()).visit();
      return root.answer();
    });
  }

private:
  explicit TraversalFrame(std::coroutine_handle<promise_type> handle) : handle_(handle) {}
  std::coroutine_handle<promise_type> handle_;
};

// The arguments of a child call live in the parent's co_await expression through its resumption.
template <class Function, class... Args> auto visit(Function &&function, Args &&...args) {
  return [function = std::forward<Function>(function),
          arguments = std::forward_as_tuple(std::forward<Args>(args)...)]() mutable {
    return std::apply(function, std::move(arguments));
  };
}

// For mutually dependent operations that take different arguments or return different types.
template <class Answer> using Traversal = TraversalFrame<std::monostate, Answer>;

} // namespace marble
