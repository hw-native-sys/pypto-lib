// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "call_config.h"
#include "runtime_c_api.h"
#include "task_args.h"
#include <acl/acl.h>
#include <array>
#include <cstdint>
#include <fstream>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <vector>

using namespace std;
namespace py = pybind11;

static void check(int rc, const char *op) {
  if (rc != 0)
    throw runtime_error(string(op) + " failed with " + to_string(rc));
}
static vector<uint8_t> bytes(const string &path) {
  ifstream in(path, ios::binary);
  if (!in)
    throw runtime_error("Cannot open " + path);
  return {istreambuf_iterator<char>(in), {}};
}

struct Session {
  DeviceContextHandle ctx = nullptr;
  aclrtContext context = nullptr;
  aclrtStream stream = nullptr;
  struct Graph {
    RuntimeHandle reference = nullptr;
    aclmdlRI model = nullptr;
  };
  // Decode, final prefill tile group, and intermediate prefill tile group.
  array<Graph, 3> graphs{};
  CallConfig config{};
  vector<uint8_t> storage;
  vector<int> registered;
  uint64_t epoch = 0;
  void *run = nullptr;
  bool prepared = false;

  Session(int device, const string &lib) {
    auto cpu = bytes(lib + "/onboard/host_build_graph/libaicpu_kernel.so");
    auto core = bytes(lib + "/onboard/host_build_graph/aicore_kernel.o");
    auto dispatcher = bytes(lib + "/dispatcher/libsimpler_aicpu_dispatcher.so");
    try {
      check(aclrtGetCurrentContext(&context), "borrow context");
      check(aclrtCreateStream(&stream), "create stream");
      ctx = create_device_context();
      if (!ctx)
        throw runtime_error("No simpler device context");
      config.aicpu_thread_num = 4;
      check(simpler_kernel_mode_init(
                ctx, device, cpu.data(), cpu.size(), core.data(), core.size(),
                dispatcher.data(), dispatcher.size(), &config, 1),
            "kernel init");
      size_t alignment = get_runtime_alignment();
      storage.resize(get_runtime_size() + alignment);
      run = reinterpret_cast<void *>(
          (reinterpret_cast<uintptr_t>(storage.data()) + alignment - 1) &
          ~(alignment - 1));
    } catch (...) {
      if (ctx && finalize_device(ctx) == 0)
        destroy_device_context(ctx);
      if (stream)
        aclrtDestroyStream(stream);
      throw;
    }
  }
  Session(const Session &) = delete;
  Session &operator=(const Session &) = delete;
  void bind() { check(aclrtSetCurrentContext(context), "bind context"); }
  int reg(uintptr_t ptr, size_t n) {
    bind();
    int cid = registered.size();
    check(simpler_kernel_mode_prepare_callable(
              ctx, cid, reinterpret_cast<void *>(ptr), n),
          "register");
    registered.push_back(cid);
    return cid;
  }
  void
  submit(int cid,
         const vector<tuple<uintptr_t, vector<uint32_t>, int, bool>> &tensors,
         const vector<uint64_t> &scalars, int slot) {
    bind();
    bool capture = slot >= 0;
    Graph *entry = capture ? &graphs.at(slot) : nullptr;
    if (prepared || (entry && (entry->model || entry->reference)))
      throw runtime_error("Previous preparation is still live");
    ChipStorageTaskArgs args;
    for (const auto &[ptr, shape, dtype, host] : tensors) {
      args.add_tensor(
          make_tensor_external(reinterpret_cast<void *>(ptr), shape.data(),
                               shape.size(), static_cast<DataType>(dtype),
                               host ? AddressSpace::HOST : AddressSpace::DEVICE,
                               TensorTransfer::NONE));
    }
    for (auto scalar : scalars)
      args.add_scalar(scalar);
    memset(run, 0, get_runtime_size());
    NativeRunDescriptor desc{};
    desc.generation = desc.run_epoch = desc.dispatch_id = ++epoch;
    desc.prepare_purpose =
        capture ? SIMPLER_PREPARE_CAPTURE : SIMPLER_PREPARE_EAGER;
    check(simpler_prepare_run(ctx, run, cid, &args, &config, &desc), "prepare");
    prepared = true;
    if (capture) {
      check(simpler_retain_run_resources(ctx, run, stream, &entry->reference),
            "retain");
      check(aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL),
            "begin capture");
      int launch = simpler_launch_run_on_stream(ctx, run, stream, nullptr);
      int end = aclmdlRICaptureEnd(stream, &entry->model);
      check(launch, "record");
      check(end, "end capture");
    } else {
      check(simpler_launch_run_on_stream(ctx, run, stream, nullptr),
            "eager launch");
      check(aclrtSynchronizeStreamWithTimeout(stream, 60000), "wait eager");
    }
    check(simpler_finalize_run(ctx, run), "finalize");
    prepared = false;
  }
  void replay(int slot) {
    bind();
    auto graph = graphs.at(slot).model;
    if (!graph)
      throw runtime_error("No recorded graph");
    check(aclmdlRIExecuteAsync(graph, stream), "replay");
    check(aclrtSynchronizeStreamWithTimeout(stream, 60000), "wait replay");
  }
  void discard(int slot) {
    bind();
    auto &entry = graphs.at(slot);
    if (entry.model) {
      check(aclmdlRIDestroy(entry.model), "destroy graph");
      entry.model = nullptr;
    }
    if (entry.reference) {
      check(simpler_release_run_resources(ctx, entry.reference),
            "release graph");
      entry.reference = nullptr;
    }
  }
  void close() {
    if (!ctx && !stream)
      return;
    bind();
    check(aclrtSynchronizeStreamWithTimeout(stream, 60000), "drain stream");
    if (prepared) {
      check(simpler_finalize_run(ctx, run), "finalize pending");
      prepared = false;
    }
    for (size_t slot = 0; slot < graphs.size(); ++slot)
      discard(slot);
    while (!registered.empty()) {
      check(simpler_unregister_callable(ctx, registered.back()), "unregister");
      registered.pop_back();
    }
    if (ctx) {
      check(finalize_device(ctx), "close kernel context");
      destroy_device_context(ctx);
      ctx = nullptr;
    }
    check(aclrtDestroyStream(stream), "destroy stream");
    stream = nullptr;
  }
};
PYBIND11_MODULE(_qwen_capture, m) {
  py::class_<Session>(m, "Session")
      .def(py::init<int, const string &>())
      .def("reg", &Session::reg)
      .def("submit", &Session::submit, py::call_guard<py::gil_scoped_release>())
      .def("replay", &Session::replay, py::call_guard<py::gil_scoped_release>())
      .def("discard", &Session::discard)
      .def("close", &Session::close);
}
