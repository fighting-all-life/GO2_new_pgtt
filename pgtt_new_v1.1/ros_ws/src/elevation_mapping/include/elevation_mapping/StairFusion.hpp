#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace elevation_mapping {
namespace stairs {

struct Config {
  bool enabled = false;
  double noiseFloor = 0.012;   // m, lower bound on observation standard deviation
  double varianceRate = 0.0001;  // m^2/s
  double memory = 2.;
  double edge = .045;
  double driftLimit = .008;

  void validate() const {
    if (!(noiseFloor > 0 && varianceRate >= 0 && memory > 0 && edge > 0 &&
          driftLimit >= 0 && driftLimit < edge &&
          std::isfinite(noiseFloor + varianceRate + memory + edge + driftLimit)))
      throw std::invalid_argument("Invalid stair_fusion parameters");
  }
};

struct Return {
  int cell;
  float z, variance;
  unsigned int point;
};

// One representative per cell per scan. A vertical riser should not gain
// arbitrarily high precision simply because the beam hit it many times.
inline void reduce(std::vector<Return>& scan) {
  std::sort(scan.begin(), scan.end(), [](const Return& a, const Return& b) {
    if (a.cell != b.cell) return a.cell < b.cell;
    if (a.z != b.z) return a.z < b.z;
    return a.variance < b.variance;
  });
  size_t out = 0;
  for (size_t i = 0; i < scan.size();) {
    size_t end = i + 1;
    while (end < scan.size() && scan[end].cell == scan[i].cell) ++end;
    scan[out++] = scan[i + (end - i) / 2];
    i = end;
  }
  scan.resize(out);
}

// Estimate a common *vertical* offset only on overlapping, consistent cells.
// Never infer tilt from the floor: the robot may actually be on a ramp.
inline float drift(std::vector<float>& residuals, const Config& c) {
  if (!c.driftLimit || residuals.size() < 64) return 0.f;
  const auto mid = residuals.begin() + residuals.size() / 2;
  std::nth_element(residuals.begin(), mid, residuals.end());
  const float dz = *mid;
  if (std::abs(dz) > c.edge || std::abs(dz) < .002) return 0.f;
  const auto agree = std::count_if(residuals.begin(), residuals.end(),
      [dz, &c](float v) { return std::abs(v - dz) < c.edge * .5; });
  if (agree * 4 < 3 * static_cast<long>(residuals.size())) return 0.f;
  return std::max<float>(-c.driftLimit, std::min<float>(c.driftLimit, dz));
}

struct Cell {
  float &z, &p, &seen, &pending, &pendingAt, &confidence;

  bool valid(float now, const Config& c) const {
    return std::isfinite(z) && std::isfinite(p) && p >= 0 && std::isfinite(seen)
        && now >= seen && now - seen <= c.memory;
  }

  void predict(float now, float dt, float dz, const Config& c) {
    if (!valid(now, c)) {
      z = p = seen = pending = pendingAt = std::numeric_limits<float>::quiet_NaN();
      confidence = 0;
      return;
    }
    z += dz;
    pending += dz;
    p += dt * c.varianceRate;
    const float r = c.noiseFloor * c.noiseFloor;
    confidence = (1.f - (now - seen) / c.memory) * r / (r + p);
  }

  bool observe(const Return& m, float now, float pMin, const Config& c) {
    const float r = std::max<float>(c.noiseFloor * c.noiseFloor, m.variance);
    const bool fresh = !valid(now, c);
    const float difference = std::abs(m.z - z);
    const bool jump = !fresh && (difference > c.edge || difference > 3.f * std::sqrt(p + r));
    if (jump && !(now > pendingAt && now - pendingAt <= .35f &&
                  std::abs(m.z - pending) < c.edge * .65)) {
      pending = m.z;
      pendingAt = now;
      confidence *= .5f;
      return false;
    }
    if (fresh || jump) {
      z = m.z;
      p = r;
    } else {
      const float k = p / (p + r);
      z += k * (m.z - z);
      p = std::max(pMin, (1.f - k) * p);
    }
    seen = now;
    confidence = r / (r + p);
    pending = pendingAt = std::numeric_limits<float>::quiet_NaN();
    return true;
  }
};

}  // namespace stairs
}  // namespace elevation_mapping
