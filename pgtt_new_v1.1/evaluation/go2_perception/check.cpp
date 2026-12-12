// Exercise the same C++ kernels used in the two ROS nodes.
#include "elevation_mapping/StairFusion.hpp"
#include "heightmap_node/StairSample.hpp"
#include <cassert>
#include <iostream>

int main() {
  using namespace elevation_mapping::stairs;
  Config c;
  c.validate();
  constexpr float floorP = .003f*.003f;
  std::vector<Return> hits = {{8,.13f,0,0},{7,0,0,1},{8,.128f,0,2},{8,.40f,0,3}};
  reduce(hits);
  assert(hits.size()==2 && hits[1].z==.13f);

  float z=NAN, p=NAN, seen=NAN, pending=NAN, t=NAN, confidence=NAN;
  Cell a{z,p,seen,pending,t,confidence};
  assert(a.observe(hits[0],0,floorP,c) && z==0 && p>0);
  a.predict(.1f,.1f,0,c);
  assert(!a.observe(hits[1],.1f,floorP,c) && z==0);
  assert(!a.observe(hits[1],.1f,floorP,c) && z==0);
  assert(a.observe(hits[1],.2f,floorP,c) && z==.13f);
  assert(a.observe({7,.14f,0,4},.3f,floorP,c) && z>.13f && z<.14f);
  const float before=p;
  a.predict(1.3f,1.f,0,c);
  assert(p>before && confidence>0 && confidence<.5f);
  a.predict(2.4f,1.1f,0,c);
  assert(!std::isfinite(z) && confidence==0);
  assert(a.observe(hits[0],2.5f,floorP,c) && z==0);

  auto unknown=[](int,int){return NAN;};
  assert(!std::isfinite(stair_sample::supported(unknown,NAN,4,.045f)));
  auto curb=[](int x,int){return x<0?0.f:.13f;};
  assert(stair_sample::supported(curb,0,4,.045f)==.13f);
  auto spike=[](int x,int y){return (x||y)?.13f:.47f;};
  assert(stair_sample::supported(spike,.47f,4,.045f)==.13f);
  std::vector<float> residuals(100,.013f);
  assert(std::abs(drift(residuals,c)-.008f)<1e-6);
  std::fill(residuals.begin(), residuals.begin()+50, -.13f);
  assert(drift(residuals,c)==0);
  std::cout << "Grid checks passed\n";
}
