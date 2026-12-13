// Receives compiled kernels over TCP, loads them onto the GPU, and runs them.
// The wire protocol is described in rcuda.hpp.
//
//   g++ -std=c++17 -Wall -I/opt/cuda/include server.cpp -lcuda -o server
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include "rcuda.hpp"

#define PORT 6969

typedef std::vector<char> Bytes;

// Throws instead of exiting, so a bad request can't take the server down.
static void check(CUresult r, const char* what) {
  if (r == CUDA_SUCCESS) return;
  const char* msg = nullptr;
  cuGetErrorString(r, &msg);
  throw std::runtime_error(std::string(what) + " failed: " + (msg ? msg : "unknown error"));
}
#define CU(call) check(call, #call)

// ---- GPU ----

struct Param { size_t offset, size; };

struct Kernel {
  std::string name;
  CUfunction fn;
  std::vector<Param> params;
  size_t argBytes;  // size of the packed argument buffer
};

// Unloads the module once no kernel refers to it any more.
typedef std::shared_ptr<CUmod_st> ModulePtr;

struct LoadedKernel {
  Kernel kernel;
  ModulePtr module;
};
typedef std::map<std::string, LoadedKernel> KernelMap;

struct DeviceBuffer {
  CUdeviceptr ptr = 0;
  size_t size;
  explicit DeviceBuffer(size_t n) : size(n) { CU(cuMemAlloc(&ptr, n)); }
  ~DeviceBuffer() { cuMemFree(ptr); }
  DeviceBuffer(const DeviceBuffer&) = delete;
};

static ModulePtr loadModule(Bytes image) {
  image.push_back('\0');  // PTX is text and must be NUL-terminated

  char log[8192] = "";
  CUjit_option opts[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void* vals[] = {log, (void*)sizeof(log)};

  CUmodule mod;
  CUresult r = cuModuleLoadDataEx(&mod, image.data(), 2, opts, vals);
  check(r, log[0] ? (std::string(log) + "\ncuModuleLoadDataEx").c_str() : "cuModuleLoadDataEx");
  return ModulePtr(mod, cuModuleUnload);
}

// Ask the driver which kernels the module holds and how their args are laid out.
static std::vector<Kernel> listKernels(CUmodule mod) {
  unsigned count = 0;
  CU(cuModuleGetFunctionCount(&count, mod));
  std::vector<CUfunction> fns(count);
  CU(cuModuleEnumerateFunctions(fns.data(), count, mod));

  std::vector<Kernel> kernels;
  for (CUfunction fn : fns) {
    const char* name;
    CU(cuFuncGetName(&name, fn));
    Kernel k{name, fn, {}, 0};
    Param p;
    // Returns CUDA_ERROR_INVALID_VALUE once the index is past the last param.
    for (size_t i = 0; cuFuncGetParamInfo(fn, i, &p.offset, &p.size) == CUDA_SUCCESS; i++) {
      k.params.push_back(p);
      k.argBytes = p.offset + p.size;
    }
    kernels.push_back(k);
  }
  return kernels;
}

// ---- Requests ----

// Walks a payload, refusing to read past its end.
struct Reader {
  const char* p;
  size_t left;

  const char* take(size_t n) {
    if (n > left) throw std::runtime_error("malformed request: payload too short");
    const char* start = p;
    p += n;
    left -= n;
    return start;
  }
  template <typename T> T get() {
    T value;
    memcpy(&value, take(sizeof(T)), sizeof(T));
    return value;
  }
};

// Loading a kernel whose name is already taken replaces the old one.
static Bytes handleLoad(KernelMap& kernels, Bytes image) {
  ModulePtr mod = loadModule(std::move(image));
  std::string names;
  for (const Kernel& k : listKernels(mod.get())) {
    kernels[k.name] = LoadedKernel{k, mod};
    names += k.name + "\n";
  }
  fprintf(stderr, "loaded:\n%s", names.c_str());
  return Bytes(names.begin(), names.end());
}

static Bytes handleRun(const KernelMap& kernels, const Bytes& payload) {
  Reader in{payload.data(), payload.size()};
  RunHeader run = in.get<RunHeader>();
  const char* nameStart = in.take(run.nameLength);
  std::string name(nameStart, run.nameLength);

  auto found = kernels.find(name);
  if (found == kernels.end()) throw std::runtime_error("no such kernel: " + name);
  const Kernel& k = found->second.kernel;
  if (run.argCount != k.params.size())
    throw std::runtime_error(name + " takes " + std::to_string(k.params.size()) +
                             " args, got " + std::to_string(run.argCount));

  // Args are one flat byte buffer, so no C++ signature is needed to launch.
  Bytes args(k.argBytes);
  std::vector<std::unique_ptr<DeviceBuffer>> buffers;
  std::vector<DeviceBuffer*> outputs;

  for (size_t i = 0; i < k.params.size(); i++) {
    const Param& param = k.params[i];
    ArgHeader arg = in.get<ArgHeader>();
    if (arg.kind > ARG_INOUT)
      throw std::runtime_error("arg " + std::to_string(i) + ": unknown kind");

    size_t passedSize = arg.kind == ARG_VALUE ? arg.size : sizeof(CUdeviceptr);
    if (passedSize != param.size)
      throw std::runtime_error("arg " + std::to_string(i) + ": kernel expects " +
                               std::to_string(param.size) + " bytes, got " +
                               std::to_string(passedSize));

    if (arg.kind == ARG_VALUE) {
      memcpy(args.data() + param.offset, in.take(arg.size), arg.size);
      continue;
    }

    const char* data = arg.kind == ARG_OUT ? nullptr : in.take(arg.size);
    buffers.push_back(std::make_unique<DeviceBuffer>(arg.size));
    DeviceBuffer* buf = buffers.back().get();
    if (data) CU(cuMemcpyHtoD(buf->ptr, data, arg.size));
    else CU(cuMemsetD8(buf->ptr, 0, arg.size));
    if (arg.kind != ARG_IN) outputs.push_back(buf);
    memcpy(args.data() + param.offset, &buf->ptr, sizeof(buf->ptr));
  }
  if (in.left) throw std::runtime_error("malformed request: trailing bytes");

  size_t argBytes = args.size();
  void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, args.data(),
                   CU_LAUNCH_PARAM_BUFFER_SIZE, &argBytes,
                   CU_LAUNCH_PARAM_END};
  CU(cuLaunchKernel(k.fn, run.grid[0], run.grid[1], run.grid[2],
                    run.block[0], run.block[1], run.block[2], 0, nullptr, nullptr, extra));
  CU(cuCtxSynchronize());

  size_t total = 0;
  for (DeviceBuffer* buf : outputs) total += buf->size;
  Bytes result(total);
  size_t at = 0;
  for (DeviceBuffer* buf : outputs) {
    CU(cuMemcpyDtoH(result.data() + at, buf->ptr, buf->size));
    at += buf->size;
  }
  fprintf(stderr, "ran %s, returning %zu bytes\n", name.c_str(), total);
  return result;
}

// ---- Network ----

// TCP is a byte stream: one read() may return only part of a message.
static bool readAll(int fd, void* dst, size_t n) {
  char* p = (char*)dst;
  while (n > 0) {
    ssize_t got = read(fd, p, n);
    if (got <= 0) return false;
    p += got;
    n -= got;
  }
  return true;
}

static bool sendAll(int fd, const void* src, size_t n) {
  const char* p = (const char*)src;
  while (n > 0) {
    ssize_t sent = send(fd, p, n, MSG_NOSIGNAL);  // no SIGPIPE if the client left
    if (sent <= 0) return false;
    p += sent;
    n -= sent;
  }
  return true;
}

static bool reply(int fd, Status status, const Bytes& payload) {
  MsgHeader header{status, payload.size()};
  return sendAll(fd, &header, sizeof(header)) && sendAll(fd, payload.data(), payload.size());
}

static bool replyError(int fd, const std::string& msg) {
  fprintf(stderr, "error: %s\n", msg.c_str());
  return reply(fd, STATUS_ERROR, Bytes(msg.begin(), msg.end()));
}

// Serves requests until the client disconnects.
static void serveClient(int fd, KernelMap& kernels) {
  MsgHeader header;
  while (readAll(fd, &header, sizeof(header))) {
    if (header.length > MAX_PAYLOAD) {
      replyError(fd, "payload too large");
      return;
    }
    Bytes payload(header.length);
    if (!readAll(fd, payload.data(), payload.size())) return;

    bool ok;
    try {
      Bytes result;
      if (header.type == LOAD) result = handleLoad(kernels, std::move(payload));
      else if (header.type == RUN) result = handleRun(kernels, payload);
      else throw std::runtime_error("unknown message type");
      ok = reply(fd, STATUS_OK, result);
    } catch (const std::exception& e) {
      ok = replyError(fd, e.what());
      // A kernel that faults (e.g. a bad pointer) breaks CUDA for this whole
      // process, and only a restart fixes it.
      if (cuCtxSynchronize() != CUDA_SUCCESS) {
        fprintf(stderr, "GPU context is broken, exiting\n");
        close(fd);
        exit(EXIT_FAILURE);
      }
    }
    if (!ok) return;
  }
}

int main() {
  int server_fd, new_socket;

  try {
    CUdevice dev;
    CUcontext ctx;
    CU(cuInit(0));
    CU(cuDeviceGet(&dev, 0));
    CU(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU(cuCtxSetCurrent(ctx));
  } catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    exit(EXIT_FAILURE);
  }

  if ((server_fd = socket(AF_INET, SOCK_STREAM, 0)) < 0) {
    perror("In socket");
    exit(EXIT_FAILURE);
  }

  // Lets the server restart right away instead of "Address already in use".
  int yes = 1;
  setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

  struct sockaddr_in address = {};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = INADDR_ANY;
  address.sin_port = htons(PORT);

  if (bind(server_fd, (struct sockaddr *)&address, sizeof(address)) < 0) {
    perror("In bind");
    exit(EXIT_FAILURE);
  }

  if (listen(server_fd, 10) < 0) {
    perror("In listen");
    exit(EXIT_FAILURE);
  }
  fprintf(stderr, "listening on port %d\n", PORT);

  KernelMap kernels;  // outlives connections: load once, run from any client
  while(1) {
    if ((new_socket = accept(server_fd, nullptr, nullptr)) < 0) {
      perror("In accept");
      exit(EXIT_FAILURE);
    }
    // Without this, small replies stall for ~40 ms waiting on the client's ACK.
    setsockopt(new_socket, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    serveClient(new_socket, kernels);
    close(new_socket);
  }
}
