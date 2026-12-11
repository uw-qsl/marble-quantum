// The stars' anticommutation check (Stars.h): every member must anticommute with every other and with the head. It is
// decided from the gates: products of p and q distinct gates (physicists: Majorana operators) sharing s of them
// anticommute iff pq − s is odd.

#include "Construct/Stars.h"

namespace marble::construct {

bool anticommute(const std::vector<std::vector<StarSite>> &members) {
  const auto same = [](const StarSite &a, const StarSite &b) {
    return a.dx == b.dx && a.dy == b.dy && a.lane == b.lane && a.isY == b.isY;
  };
  const std::vector<StarSite> head{StarSite{.dx = 0, .dy = 0, .lane = 0, .isY = false}};
  for (std::size_t i = 0; i < members.size(); ++i) {
    for (std::size_t a = 0; a < members[i].size(); ++a) {
      for (std::size_t b = a + 1; b < members[i].size(); ++b) {
        if (same(members[i][a], members[i][b])) {
          return false; // a gate twice
        }
      }
    }
    for (std::size_t j = 0; j <= members.size(); ++j) {
      if (j == i) {
        continue;
      }
      const std::vector<StarSite> &other = j == members.size() ? head : members[j];
      std::size_t shared = 0;
      for (const StarSite &a : members[i]) {
        shared += static_cast<std::size_t>(std::ranges::count_if(other, [&](const StarSite &b) { return same(a, b); }));
      }
      if ((members[i].size() * other.size() - shared) % 2 == 0) {
        return false;
      }
    }
  }
  return true;
}

} // namespace marble::construct
