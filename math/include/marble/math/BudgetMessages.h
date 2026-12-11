#pragma once

namespace marble::math {

// Switch this thread's budget advice to Python keyword arguments. Return the previous spelling for scoped callers.
bool use_python_budget_messages(bool enabled);
[[nodiscard]] bool python_budget_messages_enabled();

} // namespace marble::math
