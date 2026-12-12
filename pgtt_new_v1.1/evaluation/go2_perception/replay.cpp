// Host-only comparison. No ROS, no actuators. State rows: z,P,time,candidate,candidateTime,confidence.
#include "elevation_mapping/StairFusion.hpp"
#include "heightmap_node/StairSample.hpp"

using namespace elevation_mapping::stairs;
constexpr int N = 50;
constexpr int Count = N * N;
constexpr float minP = .003f*.003f;
extern "C" int lookup(const float*,const int*,float*,const double*);

extern "C" int replay(float* state, const float* obs, const int* index, float* out,
                      float now, float dt, int robust, const double* cfg) {
  auto cell = [&](int k) -> Cell {
    auto v = state + k*6;
    return {v[0],v[1],v[2],v[3],v[4],v[5]};
  };
  Config c{true,cfg[0],cfg[1],cfg[2],cfg[3],cfg[4]};
  std::vector<Return> scan;
  std::vector<float> overlap;
  for (int k=0;k<Count;++k) {
    if (!std::isfinite(obs[k])) continue;
    scan.push_back({k,obs[k],.000144f,static_cast<unsigned int>(k)});
    auto old = cell(k);
    if (old.valid(now,c)) overlap.push_back(obs[k]-old.z);
  }
  if (robust) {
    reduce(scan);
    const float dz=drift(overlap,c);
    for (int k=0;k<Count;++k) cell(k).predict(now,dt,dz,c);
    for (auto& m:scan) cell(m.cell).observe(m,now,minP,c);
  } else {
    // Former add() for one return/cell, alpha=1 and one-second scanning duration.
    for (auto& m:scan) {
      auto a = cell(m.cell);
      float r = 1e-11f * m.variance;
      if (!std::isfinite(a.z)) { a.z=m.z; a.p=r; }
      else if (std::abs(m.z-a.z) > 2.5f*std::sqrt(a.p)) {
        if (!(now-a.seen<=1.f)) a.p+=minP;
      } else {
        a.z=(a.p*m.z+r*a.z)/(a.p+r);
        a.p=r*a.p/(a.p+r);
        a.seen=now;
      }
      a.p=std::max(minP,a.p);
      if (a.p>.0009f) a.z=NAN;
    }
  }
  // Approximate the fixed minimum-variance ellipse on a 3 cm raster.
  float fused[Count];
  for (int i=0;i<N;++i) for(int j=0;j<N;++j) {
    float z=cell(i*N+j).z;
    float sum=z, w=1.f;
    if (std::isfinite(z))
      for(int x=std::max(0,i-1);x<=std::min(N-1,i+1);++x)
        for(int y=std::max(0,j-1);y<=std::min(N-1,j+1);++y) {
          float v=cell(x*N+y).z;
          if ((i==x && j==y) || !std::isfinite(v)) continue;
          float a=(x==i || y==j) ? .2304f : .0531f;
          if (robust && std::abs(v-z)>c.edge) a*=std::abs(v-z)<.095 ? cfg[6] : 0.;
          sum+=a*v;
          w+=a;
        }
    fused[i*N+j]=sum/w;
  }

  if (robust == 2) {
    std::copy(fused, fused+Count, out);
    return 0;
  }
  return lookup(fused,index,out,cfg);
}

extern "C" int lookup(const float* fused,const int* index,float* out,const double* cfg) {
  int missing = 0;
  const int radius = static_cast<int>(cfg[5]/.03);
  for (int i=0;i<99;++i) {
    const int a=index[i]/N,b=index[i]%N;
    auto read = [&](int dx, int dy) -> float {
      const int x=a+dx, y=b+dy;
      if(x<0 || x>=N || y<0 || y>=N) return NAN;
      return fused[x*N+y];
    };
    float filled=read(0,0);
    if (!std::isfinite(filled)) {
      std::vector<float> patch;
      for(int x=-radius;x<=radius;++x)
        for(int y=-radius;y<=radius;++y)
          if(std::isfinite(read(x,y))) patch.push_back(read(x,y));
      if(!patch.empty()) {
        auto p=patch.begin()+patch.size()/2;
        std::nth_element(patch.begin(),p,patch.end());
        filled=*p;
      }
    }
    out[i]=cfg[7] ? stair_sample::supported(read,filled,radius,cfg[3])
                  : (std::isfinite(filled) ? filled : 0.f);
    if(!std::isfinite(out[i])) ++missing;
  }
  return missing;
}
