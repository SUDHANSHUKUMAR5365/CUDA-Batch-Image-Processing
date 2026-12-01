#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs = std::filesystem;
using Byte = unsigned char;
void Check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Image { int w, h; std::vector<Byte> pixels; };
// The dataset generator writes binary PPM with a simple whitespace header.
Image Read(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  std::string magic; int w = 0, h = 0, maxval = 0;
  f >> magic >> w >> h >> maxval;
  if (!f || magic != "P6" || w <= 0 || h <= 0 || w > 8192 || h > 8192 || maxval != 255)
    throw std::runtime_error("Invalid PPM: " + path.string());
  f.get();
  Image img{w, h, std::vector<Byte>(size_t(w)*h*3)};
  if (!f.read(reinterpret_cast<char*>(img.pixels.data()), img.pixels.size()))
    throw std::runtime_error("Truncated image: " + path.string());
  return img;
}
void Save(const fs::path& path, const std::vector<Byte>& data, int w, int h) {
  std::ofstream f(path, std::ios::binary);
  f << "P5\n" << w << ' ' << h << "\n255\n";
  f.write(reinterpret_cast<const char*>(data.data()), data.size());
  if (!f) throw std::runtime_error("Cannot save " + path.string());
}
__host__ __device__ int Clamp(int x, int hi) { return x < 0 ? 0 : (x > hi ? hi : x); }
__host__ __device__ Byte Gray(const Byte* p) { return (77*p[0]+150*p[1]+29*p[2]+128)/256; }
__host__ __device__ Byte Blur(const Byte* p, int x, int y, int w, int h) {
  int sum = 0;
  for (int j=-1;j<=1;++j) for(int i=-1;i<=1;++i)
    sum += (i==0?2:1)*(j==0?2:1)*p[Clamp(y+j,h-1)*w+Clamp(x+i,w-1)];
  return (sum+8)/16;
}
__host__ __device__ Byte Edge(const Byte* p,int x,int y,int w,int h) {
  int gx=0, gy=0;
  for(int j=-1;j<=1;++j) for(int i=-1;i<=1;++i) {
    int v=p[Clamp(y+j,h-1)*w+Clamp(x+i,w-1)];
    gx+=i*(j==0?2:1)*v; gy+=j*(i==0?2:1)*v;
  }
  int magnitude=(gx<0?-gx:gx)+(gy<0?-gy:gy);
  return Clamp(magnitude,255);
}
__global__ void GrayscaleKernel(const Byte* rgb, Byte* gray,int n) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) gray[i]=Gray(rgb+3*i);
}
__global__ void GaussianKernel(const Byte* gray,Byte* blur,int w,int h) {
  int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x<w && y<h) blur[y*w+x]=Blur(gray,x,y,w,h);
}
__global__ void SobelKernel(const Byte* blur,Byte* edge,int w,int h) {
  int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x<w && y<h) edge[y*w+x]=Edge(blur,x,y,w,h);
}
struct Result { std::vector<Byte> gray, blur, edge; explicit Result(size_t n):gray(n),blur(n),edge(n){} };
struct DeviceBuffer {
  Byte* p=nullptr;
  explicit DeviceBuffer(size_t n) { Check(cudaMalloc(&p,n)); }
  ~DeviceBuffer(){ cudaFree(p); }
  DeviceBuffer(const DeviceBuffer&)=delete;
  DeviceBuffer& operator=(const DeviceBuffer&)=delete;
};
struct Event {
  cudaEvent_t e;
  Event(){ Check(cudaEventCreate(&e)); }
  ~Event(){ cudaEventDestroy(e); }
};
void Cpu(const Image& img, Result& r) {
  int w=img.w,h=img.h;
  for(int i=0;i<w*h;++i) r.gray[i]=Gray(img.pixels.data()+3*i);
  for(int y=0;y<h;++y) for(int x=0;x<w;++x) r.blur[y*w+x]=Blur(r.gray.data(),x,y,w,h);
  for(int y=0;y<h;++y) for(int x=0;x<w;++x) r.edge[y*w+x]=Edge(r.blur.data(),x,y,w,h);
}
float Gpu(const Image& img,Result& r) {
  int w=img.w,h=img.h,n=w*h;
  DeviceBuffer rgb(3ull*n),gray(n),blur(n),edge(n);
  Event start,stop;
  Check(cudaMemcpy(rgb.p,img.pixels.data(),3ull*n,cudaMemcpyHostToDevice));
  Check(cudaEventRecord(start.e));
  GrayscaleKernel<<<(n+255)/256,256>>>(rgb.p,gray.p,n); Check(cudaGetLastError());
  dim3 block(16,16),grid((w+15)/16,(h+15)/16);
  GaussianKernel<<<grid,block>>>(gray.p,blur.p,w,h); Check(cudaGetLastError());
  SobelKernel<<<grid,block>>>(blur.p,edge.p,w,h); Check(cudaGetLastError());
  Check(cudaEventRecord(stop.e)); Check(cudaEventSynchronize(stop.e));
  float ms=0; Check(cudaEventElapsedTime(&ms,start.e,stop.e));
  Check(cudaMemcpy(r.gray.data(),gray.p,n,cudaMemcpyDeviceToHost));
  Check(cudaMemcpy(r.blur.data(),blur.p,n,cudaMemcpyDeviceToHost));
  Check(cudaMemcpy(r.edge.data(),edge.p,n,cudaMemcpyDeviceToHost));
  return ms;
}
int main(int argc,char** argv) try {
  fs::path input="input",output="output"; int limit=0;
  for(int i=1;i<argc;++i) {
    std::string arg=argv[i];
    if(arg=="--help") { std::cout<<"Usage: batch_image --input DIR --output DIR [--limit N]\n"; return 0; }
    if(i+1==argc) throw std::runtime_error("Missing argument: "+arg);
    if(arg=="--input") input=argv[++i]; else if(arg=="--output") output=argv[++i];
    else if(arg=="--limit") { limit=std::stoi(argv[++i]); if(limit<1) throw std::runtime_error("Invalid limit"); }
    else throw std::runtime_error("Unknown argument: "+arg);
  }
  std::vector<fs::path> files;
  for(const auto& e:fs::directory_iterator(input)) if(e.is_regular_file() && e.path().extension()==".ppm") files.push_back(e.path());
  std::sort(files.begin(),files.end());
  if(limit && files.size()>size_t(limit)) files.resize(limit);
  if(files.empty()) throw std::runtime_error("No PPM files found");
  cudaDeviceProp prop{}; Check(cudaGetDeviceProperties(&prop,0)); Check(cudaSetDevice(0)); Check(cudaFree(nullptr));
  std::cout<<"GPU: "<<prop.name<<"\nBatch size: "<<files.size()<<'\n';
  for(auto dir:{"grayscale","blurred","edges"}) fs::create_directories(output/dir);
  fs::create_directories("results");
  std::ofstream csv("results/performance.csv");
  if(!csv) throw std::runtime_error("Cannot open performance CSV");
  csv<<"image,width,height,cpu_ms,gpu_kernel_ms,gpu_pipeline_ms,verified\n";
  double cpu_total=0,kernel_total=0,gpu_total=0; unsigned long long pixels=0;
  for(size_t i=0;i<files.size();++i) {
    Image img=Read(files[i]); size_t n=size_t(img.w)*img.h; Result cpu(n),gpu(n);
    auto a=std::chrono::steady_clock::now(); Cpu(img,cpu); auto b=std::chrono::steady_clock::now();
    float kernel=Gpu(img,gpu); auto c=std::chrono::steady_clock::now();
    double cpu_ms=std::chrono::duration<double,std::milli>(b-a).count(), gpu_ms=std::chrono::duration<double,std::milli>(c-b).count();
    if(cpu.gray!=gpu.gray || cpu.blur!=gpu.blur || cpu.edge!=gpu.edge) throw std::runtime_error("CPU/GPU mismatch: "+files[i].string());
    auto name=files[i].stem().string()+".pgm";
    Save(output/"grayscale"/name,gpu.gray,img.w,img.h); Save(output/"blurred"/name,gpu.blur,img.w,img.h); Save(output/"edges"/name,gpu.edge,img.w,img.h);
    csv<<files[i].filename().string()<<','<<img.w<<','<<img.h<<','<<cpu_ms<<','<<kernel<<','<<gpu_ms<<",true\n";
    cpu_total+=cpu_ms; kernel_total+=kernel; gpu_total+=gpu_ms; pixels+=n;
    std::cout<<"["<<i+1<<'/'<<files.size()<<"] "<<name<<" verified; GPU kernels "<<kernel<<" ms\n";
  }
  std::cout<<"Processed images: "<<files.size()<<"\nVerified images: "<<files.size()<<"\nPixels: "<<pixels<<"\nCPU total ms: "<<cpu_total<<"\nGPU kernel total ms: "<<kernel_total<<"\nGPU pipeline total ms: "<<gpu_total<<"\nCPU/GPU pipeline ratio: "<<cpu_total/gpu_total<<"\nSUCCESS\n";
  return 0;
} catch(const std::exception& e) { std::cerr<<"ERROR: "<<e.what()<<'\n'; return 1; }
