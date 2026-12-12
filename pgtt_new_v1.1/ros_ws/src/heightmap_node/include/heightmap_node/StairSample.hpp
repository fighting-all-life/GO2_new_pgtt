#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

namespace stair_sample {

// Return a measured surface, never the midpoint between two treads.
// read(dx,dy) must return NaN outside the map or for missing/expired cells.
template<class Read>
float supported(Read read, float filled, int radius, float edge) {
  const float center = read(0, 0);
  float neighbours[8];
  int n = 0;
  for (int x = -1; x <= 1; ++x) {
    for (int y = -1; y <= 1; ++y) {
      if (!x && !y) continue;
      const float z = read(x, y);
      if (std::isfinite(z)) neighbours[n++] = z;
    }
  }
  if (std::isfinite(center)) {
    if (n < 5) return center;
    // Keep even a narrow ledge if one neighbour supports it.
    for (int i = 0; i < n; ++i)
      if (std::abs(center - neighbours[i]) < edge) return center;
    std::sort(neighbours, neighbours + n);
    return neighbours[n / 2];
  }
  if (n < 3) {
    // In a blind patch require multiple near returns at the filled height.
    int support = 0;
    if (std::isfinite(filled)) {
      for (int i = -radius; i <= radius; ++i)
        for (int j = -radius; j <= radius; ++j)
          if (std::abs(read(i, j) - filled) < edge && ++support >= 3) return filled;
    }
    return std::numeric_limits<float>::quiet_NaN();
  }
  std::sort(neighbours, neighbours + n);
  // On a split vote favor the side supported by the wider fill mask.
  if (!(n % 2) && std::isfinite(filled) &&
      std::abs(neighbours[n/2-1] - filled) < std::abs(neighbours[n/2] - filled))
    return neighbours[n/2-1];
  return neighbours[n/2];
}
}  // namespace stair_sample
