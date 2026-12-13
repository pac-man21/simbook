// The direct sum on a graphics card, against the direct sum and the tree on
// the CPU.
//
// The direct sum is the ideal job for a GPU: every body does the same simple
// loop over all the others, with no branching and no shared state, so one
// GPU thread per body works. This program runs it through OpenCL in single and
// in double precision, checks both against the CPU, and times all of them.
//
// Built only when CMake finds OpenCL. Usage: gpu_study OUTPUT_DIR

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "simbook/nbody/barnes_hut.hpp"
#include "simbook/nbody/direct.hpp"

using namespace simbook;

namespace {

// The whole computation, in OpenCL's dialect of C. It is compiled for the GPU
// when the program starts. `real` is float or double, chosen at that point.
// One copy of this function runs for each body i.
const char* kernel_source = R"(
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void accelerations(__global const real* x, __global const real* y, __global const real* m,
                            const int n, const real eps2,
                            __global real* ax, __global real* ay) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const real xi = x[i], yi = y[i];
  real sum_x = 0, sum_y = 0;
  for (int j = 0; j < n; ++j) {
    const real dx = x[j] - xi, dy = y[j] - yi;
    const real r2 = dx * dx + dy * dy + eps2;
    const real pull = (j != i) ? m[j] / (r2 * sqrt(r2)) : (real)0;
    sum_x += pull * dx;
    sum_y += pull * dy;
  }
  ax[i] = sum_x;
  ay[i] = sum_y;
}
)";

void require(cl_int status, const char* what) {
  if (status == CL_SUCCESS) return;
  std::fprintf(stderr, "OpenCL: %s failed with code %d\n", what, status);
  std::exit(1);
}

// One compiled kernel on one device, in one precision. Real is float or double.
template <class Real>
struct GpuDirect {
  cl_context context;
  cl_command_queue queue;
  cl_kernel kernel;

  GpuDirect(cl_device_id device) {
    cl_int status;
    context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
    require(status, "creating a context");
    queue = clCreateCommandQueue(context, device, 0, &status);
    require(status, "creating a command queue");
    cl_program program = clCreateProgramWithSource(context, 1, &kernel_source, nullptr, &status);
    require(status, "loading the kernel source");
    const char* options = sizeof(Real) == 4 ? "-Dreal=float" : "-Dreal=double";
    if (clBuildProgram(program, 1, &device, options, nullptr, nullptr) != CL_SUCCESS) {
      char log[4096] = "";
      clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof log, log, nullptr);
      std::fprintf(stderr, "OpenCL: the kernel did not compile:\n%s\n", log);
      std::exit(1);
    }
    kernel = clCreateKernel(program, "accelerations", &status);
    require(status, "creating the kernel");
    clReleaseProgram(program);
  }

  ~GpuDirect() {
    clReleaseKernel(kernel);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
  }

  // Same job as direct_accelerations. The time this takes includes copying
  // the bodies to the card and the answer back.
  void accelerations(const std::vector<Vec2>& x, const std::vector<double>& m, double eps,
                     std::vector<Vec2>& a) {
    const std::size_t n = x.size(), bytes = n * sizeof(Real);
    std::vector<Real> xs(n), ys(n), ms(n), ax(n), ay(n);
    for (std::size_t i = 0; i < n; ++i) {
      xs[i] = static_cast<Real>(x[i].x);
      ys[i] = static_cast<Real>(x[i].y);
      ms[i] = static_cast<Real>(m[i]);
    }
    cl_int status;
    const cl_mem_flags in = CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR;
    cl_mem buf_x = clCreateBuffer(context, in, bytes, xs.data(), &status);
    require(status, "copying x to the card");
    cl_mem buf_y = clCreateBuffer(context, in, bytes, ys.data(), &status);
    require(status, "copying y to the card");
    cl_mem buf_m = clCreateBuffer(context, in, bytes, ms.data(), &status);
    require(status, "copying the masses to the card");
    cl_mem buf_ax = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &status);
    require(status, "making room for the answer");
    cl_mem buf_ay = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &status);
    require(status, "making room for the answer");

    const cl_int count = static_cast<cl_int>(n);
    const Real eps2 = static_cast<Real>(eps * eps);
    clSetKernelArg(kernel, 0, sizeof(cl_mem), &buf_x);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &buf_y);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &buf_m);
    clSetKernelArg(kernel, 3, sizeof(cl_int), &count);
    clSetKernelArg(kernel, 4, sizeof(Real), &eps2);
    clSetKernelArg(kernel, 5, sizeof(cl_mem), &buf_ax);
    clSetKernelArg(kernel, 6, sizeof(cl_mem), &buf_ay);

    // The card runs the kernel in groups of 256; round the count up to a
    // whole number of groups. The kernel ignores the extra indices.
    const std::size_t group = 256, total = (n + group - 1) / group * group;
    require(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &total, &group, 0, nullptr, nullptr),
            "starting the kernel");
    require(clEnqueueReadBuffer(queue, buf_ax, CL_TRUE, 0, bytes, ax.data(), 0, nullptr, nullptr),
            "reading the answer");
    require(clEnqueueReadBuffer(queue, buf_ay, CL_TRUE, 0, bytes, ay.data(), 0, nullptr, nullptr),
            "reading the answer");
    for (cl_mem buffer : {buf_x, buf_y, buf_m, buf_ax, buf_ay}) clReleaseMemObject(buffer);

    a.resize(n);
    for (std::size_t i = 0; i < n; ++i) a[i] = {ax[i], ay[i]};
  }
};

// Fastest run, in seconds. The minimum is the run least disturbed by whatever
// else the machine was doing. At least three runs; short ones are repeated
// until a quarter of a second has gone by, because a run of a millisecond is
// easily doubled by one badly timed interruption.
template <class Work>
double best_time(Work&& work) {
  double best = 1e300, total = 0;
  for (int run = 0; run < 3 || (total < 0.25 && run < 1000); ++run) {
    const auto start = std::chrono::steady_clock::now();
    work();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    best = std::min(best, seconds);
    total += seconds;
  }
  return best;
}

double rms_error(const std::vector<Vec2>& a, const std::vector<Vec2>& reference) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    num += norm2(a[i] - reference[i]);
    den += norm2(reference[i]);
  }
  return std::sqrt(num / den);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: gpu_study OUTPUT_DIR\n");
    return 2;
  }
  const std::filesystem::path out_dir = argv[1];
  std::filesystem::create_directories(out_dir);

  // Take the first GPU of the first platform that has one.
  cl_platform_id platforms[8];
  cl_uint n_platforms = 0;
  clGetPlatformIDs(8, platforms, &n_platforms);
  cl_device_id device = nullptr;
  for (cl_uint p = 0; p < n_platforms && !device; ++p)
    if (clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, 1, &device, nullptr) != CL_SUCCESS) device = nullptr;
  if (!device) {
    std::fprintf(stderr, "no OpenCL GPU found\n");
    return 1;
  }
  char device_name[256] = "";
  clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof device_name, device_name, nullptr);
  std::printf("GPU: %s\n", device_name);

  GpuDirect<float> gpu_single(device);
  GpuDirect<double> gpu_double(device);

  const double softening = 1e-3, theta = 0.5;
  std::ofstream f(out_dir / "gpu_runtime.csv");
  f << "n,cpu_direct_seconds,cpu_tree_seconds,gpu_single_seconds,gpu_double_seconds,"
       "gpu_single_error,gpu_double_error,cpu_tree_error\n";
  std::printf("%9s %12s %12s %12s %12s %11s %11s %11s\n", "n", "cpu direct", "cpu tree", "gpu single",
              "gpu double", "err single", "err double", "err tree");

  for (int n = 1000; n <= 1024000; n *= 2) {
    std::mt19937_64 rng(n);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<Vec2> x(n);
    std::vector<double> m(n, 1.0 / n);
    for (Vec2& p : x) p = {u(rng), u(rng)};

    std::vector<Vec2> exact(n), tree_a(n), single_a, double_a;
    BarnesHutTree tree;
    const double cpu_tree = best_time([&] {
      tree.build(x, m);
      tree.accelerations(theta, softening, true, tree_a);
    });
    const double single_s = best_time([&] { gpu_single.accelerations(x, m, softening, single_a); });
    f << n << ',';

    // The CPU direct sum is the reference for the errors. It and the double
    // precision GPU run are too slow for the two largest sizes, so those
    // rows have times for the tree and the single precision GPU run only.
    if (n <= 256000) {
      const double cpu_direct = best_time([&] { direct_accelerations(x, m, softening, exact); });
      const double double_s = best_time([&] { gpu_double.accelerations(x, m, softening, double_a); });
      const double err_single = rms_error(single_a, exact), err_double = rms_error(double_a, exact);
      const double err_tree = rms_error(tree_a, exact);
      f << cpu_direct << ',' << cpu_tree << ',' << single_s << ',' << double_s << ',' << err_single
        << ',' << err_double << ',' << err_tree << '\n';
      std::printf("%9d %12.4g %12.4g %12.4g %12.4g %11.2e %11.2e %11.2e\n", n, cpu_direct, cpu_tree,
                  single_s, double_s, err_single, err_double, err_tree);
    } else {
      f << ',' << cpu_tree << ',' << single_s << ",,,,\n";
      std::printf("%9d %12s %12.4g %12.4g\n", n, "", cpu_tree, single_s);
    }
    f.flush();
    std::fflush(stdout);
  }
  return 0;
}
