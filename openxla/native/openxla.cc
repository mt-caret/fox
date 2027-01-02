#include "openxla.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/time/time.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/future.h"
#include "xla/hlo/builder/lib/constants.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/translate/stablehlo.h"
#include "xla/literal.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/pjrt/distributed/distributed.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_api.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/shape_util.h"
#include "tsl/platform/protobuf.h"

namespace {
thread_local char last_error[4096];
struct Distributed {
  // Destroy the runtime client before the service on process zero.
  std::unique_ptr<xla::DistributedRuntimeService> coordinator;
  std::shared_ptr<xla::DistributedRuntimeClient> runtime;
  absl::Duration timeout;
  std::shared_ptr<std::atomic<bool>> failed = std::make_shared<std::atomic<bool>>(false);
  std::shared_mutex mutex;
  bool closed = false;
};

struct ClientState {
  explicit ClientState(std::unique_ptr<xla::PjRtClient> c, bool stablehlo = false)
      : value(std::move(c)), use_stablehlo(stablehlo) {}
  std::unique_ptr<Distributed> distributed;
  std::unique_ptr<xla::PjRtClient> value;
  bool use_stablehlo = false;
  std::mutex mutex;
  std::vector<xla::Future<>> pending;

  // Shutdown excludes new submissions, including those from another OCaml
  // domain. Local clients need no extra synchronization.
  absl::StatusOr<std::shared_lock<std::shared_mutex>> Begin() const {
    if (!distributed) return std::shared_lock<std::shared_mutex>();
    std::shared_lock lock(distributed->mutex);
    if (distributed->closed)
      return absl::FailedPreconditionError("Distributed client has shut down");
    if (*distributed->failed)
      return absl::UnavailableError("Lost connection to the distributed coordinator");
    return lock;
  }
  absl::Status Shutdown() {
    if (!distributed) return absl::OkStatus();
    std::unique_lock lock(distributed->mutex);
    if (distributed->closed) return absl::OkStatus();
    distributed->closed = true;
    absl::Status status;
    for (const auto& done : pending) status.Update(done.Await());
    pending.clear();
    status.Update(distributed->runtime->WaitAtBarrier(
        "openxla/shutdown", distributed->timeout, std::nullopt));
    status.Update(distributed->runtime->Shutdown());
    distributed->coordinator.reset();
    return status;
  }

  // PJRT keeps device memory and executable code alive after submission. The
  // client owns the worker threads themselves. Drain outstanding executions
  // only when the last client, executable and buffer handles are gone, never
  // by destroying the client from one of its own completion callbacks.
  void Track(const xla::Future<>& done) {
    if (done.IsKnownReady()) return;
    std::lock_guard<std::mutex> lock(mutex);
    if (pending.size() == pending.capacity()) {
      pending.erase(std::remove_if(pending.begin(), pending.end(),
                                   [](const auto& f) { return f.IsKnownReady(); }),
                    pending.end());
    }
    pending.push_back(done);
  }
  ~ClientState() {
    for (const auto& done : pending) (void)done.Await();
  }
};
using Client = std::shared_ptr<ClientState>;

// Once Execute succeeds, teardown must wait for every local replica. Even
// registering the events or joining dependency futures can fail to allocate.
struct DispatchGuard {
  const std::optional<std::vector<xla::Future<>>>& events;
  bool armed = true;
  ~DispatchGuard() {
    if (!armed || !events) return;
    for (const auto& event : *events) {
      if (event.IsValid()) (void)event.Await();
    }
  }
};

struct DocumentLayout {
  xla::XlaOp starts;
  int64_t batch, time, capacity;
  xla::XlaOp lengths, boundaries, overflow;
};

struct Builder {
  explicit Builder(const char* name) : value(name) {}
  xla::XlaBuilder value;
  bool built = false;
  bool uses_ragged_dot = false;
  int required_replicas = 0;
  int64_t parameter_count = 0;
  int64_t max_parameter = -1;
  std::vector<DocumentLayout> documents;
};
using BuilderRef = std::shared_ptr<Builder>;
struct Op { BuilderRef builder; xla::XlaOp value; };
struct Computation {
  Computation(xla::XlaComputation c, std::vector<ox_alias> a, int replicas, bool ragged)
      : value(std::move(c)), aliases(std::move(a)), required_replicas(replicas),
        uses_ragged_dot(ragged) {}
  xla::XlaComputation value;
  const std::vector<ox_alias> aliases;
  const int required_replicas;
  const bool uses_ragged_dot;
  std::mutex mutex;
  std::string hlo;
};
struct Storage {
  std::atomic<int64_t> references{1};
  Client client;
  std::unique_ptr<xla::PjRtBuffer> value;
  // All outputs (and their retained handles) share the dispatch status.
  std::shared_ptr<const xla::Future<>> completion;
  int donated_parameter = -1;
  Storage(Client c, std::unique_ptr<xla::PjRtBuffer> buffer)
      : client(std::move(c)), value(std::move(buffer)) {}
};
// One reference per populated slot or in-flight use. New references can only
// come from a live slot under its lock. Once the donor slots have been cleared,
// an execution holding the last reference has exclusive access to the storage.
struct DropReference {
  void operator()(Storage* storage) const {
    if (--storage->references == 0) delete storage;
  }
};
using Buffer = std::unique_ptr<Storage, DropReference>;
struct BufferSlot {
  explicit BufferSlot(Buffer b) : buffer(std::move(b)) {}
  std::mutex mutex;
  Buffer buffer;
};
struct Executable {
  Client client;
  std::unique_ptr<xla::PjRtLoadedExecutable> value;
  xla::ProgramShape shape;
  std::vector<ox_alias> aliases;
};

template <typename F> int Guard(F f) {
  try {
    absl::Status status = f();
    if (status.ok()) return 0;
    std::snprintf(last_error, sizeof(last_error), "%s", status.ToString().c_str());
  } catch (const std::exception& e) {
    std::snprintf(last_error, sizeof(last_error), "%s", e.what());
  } catch (...) {
    std::snprintf(last_error, sizeof(last_error), "%s", "Unknown OpenXLA exception");
  }
  return 1;
}

#define TRY(name, expression) \
  auto name##_result = (expression); \
  if (!name##_result.ok()) return name##_result.status(); \
  auto name = std::move(name##_result).value()
#define CHECK_STATUS(expression) \
  do { auto status = (expression); if (!status.ok()) return status; } while (false)

absl::Status Invalid(const char* message) { return absl::InvalidArgumentError(message); }
absl::Status Active(const BuilderRef& b) {
  return b->built ? Invalid("Builder has already been consumed by Computation.build")
                  : absl::OkStatus();
}
// Shape-dependent collectives and explicit groups constrain the global
// replica count before the builder is associated with a client.
absl::Status RequireReplicas(const BuilderRef& builder, int replicas) {
  if (replicas == 0) return absl::OkStatus();
  if (builder->required_replicas && builder->required_replicas != replicas)
    return Invalid("Collectives require different replica counts");
  builder->required_replicas = replicas;
  return absl::OkStatus();
}
xla::PrimitiveType Type(int dtype) {
  switch (dtype) {
    case OX_F32: return xla::F32;
    case OX_F64: return xla::F64;
    case OX_S32: return xla::S32;
    case OX_S64: return xla::S64;
    case OX_PRED: return xla::PRED;
    case OX_S8: return xla::S8;
    case OX_U8: return xla::U8;
    case OX_S16: return xla::S16;
    case OX_U16: return xla::U16;
    case OX_F16: return xla::F16;
    case OX_BF16: return xla::BF16;
    default: return xla::PRIMITIVE_TYPE_INVALID;
  }
}
absl::StatusOr<xla::Shape> Shape(const ox_shape& s) {
  if (Type(s.dtype) == xla::PRIMITIVE_TYPE_INVALID) return Invalid("Unsupported element type");
  if (s.rank < 0 || s.rank > OX_MAX_RANK) return Invalid("Invalid tensor rank");
  int64_t elements = 1;
  for (int i = 0; i < s.rank; ++i) {
    if (s.dims[i] < 0) return Invalid("Negative tensor dimension");
    if (s.dims[i] && elements > std::numeric_limits<int64_t>::max() / s.dims[i])
      return Invalid("Tensor dimensions overflow");
    elements *= s.dims[i];
  }
  int width = ox_width(s.dtype);
  if (elements > std::numeric_limits<int64_t>::max() / width)
    return Invalid("Tensor byte size overflows");
  return xla::ShapeUtil::MakeShape(Type(s.dtype), {s.dims, static_cast<size_t>(s.rank)});
}
absl::Status ExportShape(const xla::Shape& s, ox_shape* out) {
  if (!s.IsArray() || s.is_dynamic() || s.dimensions().size() > OX_MAX_RANK)
    return Invalid("Only static array shapes of rank at most 16 are supported");
  switch (s.element_type()) {
    case xla::F32: out->dtype = OX_F32; break;
    case xla::F64: out->dtype = OX_F64; break;
    case xla::S32: out->dtype = OX_S32; break;
    case xla::S64: out->dtype = OX_S64; break;
    case xla::PRED: out->dtype = OX_PRED; break;
    case xla::S8: out->dtype = OX_S8; break;
    case xla::U8: out->dtype = OX_U8; break;
    case xla::S16: out->dtype = OX_S16; break;
    case xla::U16: out->dtype = OX_U16; break;
    case xla::F16: out->dtype = OX_F16; break;
    case xla::BF16: out->dtype = OX_BF16; break;
    default: return Invalid("Unsupported element type");
  }
  out->rank = s.dimensions().size();
  for (int i = 0; i < out->rank; ++i) out->dims[i] = s.dimensions(i);
  return absl::OkStatus();
}
absl::Status SaveOp(const BuilderRef& builder, xla::XlaOp value, void** out) {
  TRY(shape, builder->value.GetShape(value));
  ox_shape checked;
  CHECK_STATUS(ExportShape(shape, &checked));
  *out = new Op{builder, value};
  return absl::OkStatus();
}
int OutputCount(const Executable* e) {
  const auto& result = e->shape.result();
  return result.IsTuple() ? result.tuple_shapes_size() : 1;
}

const char* Error() { return last_error; }
void Destroy(int kind, void* handle) {
  switch (kind) {
    case OX_CLIENT: delete static_cast<Client*>(handle); break;
    case OX_BUILDER: delete static_cast<BuilderRef*>(handle); break;
    case OX_OP: delete static_cast<Op*>(handle); break;
    case OX_COMPUTATION: delete static_cast<Computation*>(handle); break;
    case OX_BUFFER: delete static_cast<BufferSlot*>(handle); break;
    case OX_EXECUTABLE: delete static_cast<Executable*>(handle); break;
  }
}
int ClientCreate(int count, void** out) {
  return Guard([&]() -> absl::Status {
    xla::CpuClientOptions options;
    if (count) options.cpu_device_count = count;
    TRY(client, xla::GetXlaPjrtCpuClient(options));
    *out = new Client(std::make_shared<ClientState>(std::move(client)));
    return absl::OkStatus();
  });
}
absl::StatusOr<std::unique_ptr<Distributed>> Connect(const ox_distributed& options) {
  const auto timeout = absl::Seconds(options.timeout_seconds);
  auto session = std::make_unique<Distributed>();
  session->timeout = timeout;
  if (options.process_id == 0) {
    xla::CoordinationServiceImpl::Options server;
    server.num_nodes = options.num_processes;
    server.cluster_register_timeout = timeout;
    server.shutdown_timeout = timeout;
    server.heartbeat_timeout = timeout;
    TRY(coordinator, xla::GetDistributedRuntimeService(options.coordinator_address, server));
    session->coordinator = std::move(coordinator);
  }
  xla::DistributedRuntimeClient::Options client;
  client.node_id = options.process_id;
  client.init_timeout = timeout;
  client.shutdown_timeout = timeout;
  client.heartbeat_timeout = timeout;
  // XLA uses this option to suppress its implicit shutdown barrier in
  // both Shutdown and the destructor. Rendezvous explicitly in Shutdown
  // so a failed constructor or an OCaml finalizer never waits for peers.
  client.shutdown_on_destruction = false;
  // The upstream default callback terminates the process. Let the OCaml
  // caller observe the failure on the next submission instead.
  client.missed_heartbeat_callback = [failed = session->failed](absl::Status) {
    *failed = true;
  };
  session->runtime = xla::GetDistributedRuntimeClient(options.coordinator_address, client);
  CHECK_STATUS(session->runtime->Connect());
  return session;
}
absl::Status GpuClient(const char* plugin, const int64_t* devices, int count,
                       float fraction, int preallocate, const ox_distributed* distributed,
                       void** out) {
  // The PJRT plugin registry is process-wide and is not thread safe. Keep
  // registration, initialization and client creation under the same lock.
  static std::mutex mutex;
  static std::string registered_path;
  static bool initialized = false;
  std::lock_guard<std::mutex> lock(mutex);
  if (registered_path.empty()) {
    auto loaded = pjrt::LoadPjrtPlugin("cuda", plugin);
    if (!loaded.ok()) return loaded.status();
    registered_path = plugin;
  } else if (registered_path != plugin) {
    return Invalid("A different CUDA PJRT plugin is already registered");
  }
  if (!initialized) {
    CHECK_STATUS(pjrt::InitializePjrtPlugin("cuda"));
    initialized = true;
  }
  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"visible_devices", std::vector<int64_t>(devices, devices + count)},
      {"preallocate", preallocate != 0}, {"memory_fraction", fraction}};
  std::unique_ptr<Distributed> session;
  std::shared_ptr<xla::KeyValueStoreInterface> store;
  if (distributed) {
    TRY(connected, Connect(*distributed));
    session = std::move(connected);
    store = xla::GetDistributedKeyValueStore(session->runtime, "openxla/cuda/");
    options["node_id"] = int64_t{distributed->process_id};
    options["num_nodes"] = int64_t{distributed->num_processes};
  }
  TRY(client, xla::GetCApiClient("cuda", options, std::move(store)));
  if (client->platform_name() != "cuda" && client->platform_name() != "CUDA")
    return Invalid("The PJRT plugin did not create a CUDA client");
  if (client->addressable_device_count() != count)
    return Invalid("One or more selected CUDA devices are unavailable");
  for (int i = 0; i < count; ++i) {
    if (client->addressable_devices()[i]->local_hardware_id().value() != devices[i])
      return Invalid("CUDA device assignment does not match the requested ordinals");
  }
  if (distributed) {
    if (client->process_index() != distributed->process_id ||
        client->device_count() != int64_t{count} * distributed->num_processes)
      return Invalid("Expected the same number of CUDA devices on every process");
    for (auto* device : client->devices()) {
      if (device->process_index() != device->global_device_id().value() / count)
        return Invalid("Expected global CUDA devices in process order");
    }
  }
  auto state = std::make_shared<ClientState>(std::move(client));
  state->distributed = std::move(session);
  *out = new Client(std::move(state));
  return absl::OkStatus();
}
int GpuCreate(const char* plugin, const int64_t* devices, int count,
              float fraction, int preallocate, const ox_distributed* distributed,
              void** out) {
  return Guard([&]() {
    return GpuClient(plugin, devices, count, fraction, preallocate, distributed, out);
  });
}
absl::Status PluginClient(const char* name, const char* plugin, void** out) {
  if (!name || !name[0]) return Invalid("Missing PJRT plugin name");
  if (!plugin || !plugin[0]) return Invalid("Missing PJRT plugin path");
  static std::mutex mutex;
  static std::unordered_map<std::string, std::string> registered;
  static std::unordered_set<std::string> initialized;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = registered.find(name);
  if (it == registered.end()) {
    auto loaded = pjrt::LoadPjrtPlugin(name, plugin);
    if (!loaded.ok()) return loaded.status();
    registered.emplace(name, plugin);
  } else if (it->second != plugin) {
    return Invalid("A different PJRT plugin is already registered for this name");
  }
  if (!initialized.count(name)) {
    CHECK_STATUS(pjrt::InitializePjrtPlugin(name));
    initialized.insert(name);
  }
  absl::flat_hash_map<std::string, xla::PjRtValueType> options;
  if (std::string_view(name) == "mtl") {
    // Use the Metal runtime's unified-memory buffer cache instead of XLA's
    // default 75% BFC preallocation, and avoid redundant host-staging copies.
    options = {
        {"platform_name", std::string("METAL")},
        {"allocator", std::string("platform")},
        {"preallocate", false},
        {"memory_fraction", 1.0f},
        {"visible_devices", std::vector<int64_t>{0}},
        {"should_stage_host_to_device_transfers", false},
    };
  }
  TRY(client, xla::GetCApiClient(name, options));
  if (client->addressable_devices().empty())
    return Invalid("The PJRT plugin exposed no addressable devices");
  *out = new Client(std::make_shared<ClientState>(std::move(client), /*stablehlo=*/true));
  return absl::OkStatus();
}
int PluginCreate(const char* name, const char* plugin, void** out) {
  return Guard([&]() { return PluginClient(name, plugin, out); });
}
int ClientShutdown(void* client) {
  return Guard([&]() { return (*static_cast<Client*>(client))->Shutdown(); });
}
int ClientInfo(void* client, char* platform, char* device, size_t size) {
  return Guard([&]() -> absl::Status {
    const auto& c = *static_cast<Client*>(client);
    if (c->value->addressable_devices().empty()) return Invalid("Client has no addressable device");
    std::snprintf(platform, size, "%s", std::string(c->value->platform_name()).c_str());
    std::snprintf(device, size, "%s", std::string(c->value->addressable_devices()[0]->device_kind()).c_str());
    return absl::OkStatus();
  });
}
const std::string* CudaCapability(xla::PjRtDevice* device) {
  const auto& attributes = device->Attributes();
  auto it = attributes.find("compute_capability");
  if (it == attributes.end()) return nullptr;
  return std::get_if<std::string>(&it->second);
}

// Return a common CUDA capability only when every device in the global
// topology reports the same value. All ranks must make the same decision.
int ClientCudaCapability(void* client, char* out, size_t size) {
  return Guard([&]() -> absl::Status {
    const auto& c = *static_cast<Client*>(client);
    if (size == 0) return Invalid("Missing capability output");
    out[0] = '\0';
    auto platform = c->value->platform_name();
    if (platform != "cuda" && platform != "CUDA") return absl::OkStatus();
    const std::string* common = nullptr;
    for (auto* device : c->value->devices()) {
      const auto* cc = CudaCapability(device);
      if (!cc || (common && *common != *cc)) return absl::OkStatus();
      common = cc;
    }
    if (common && common->size() < size)
      std::memcpy(out, common->c_str(), common->size() + 1);
    return absl::OkStatus();
  });
}
int ClientDeviceCount(void* client, int local, int* out) {
  return Guard([&]() -> absl::Status {
    const auto& c = *static_cast<Client*>(client);
    *out = local ? c->value->addressable_device_count() : c->value->device_count();
    return absl::OkStatus();
  });
}
int ClientProcessIndex(void* client, int* out) {
  return Guard([&]() -> absl::Status {
    *out = (*static_cast<Client*>(client))->value->process_index();
    return absl::OkStatus();
  });
}
int ClientBytesInUse(void* client, int64_t* out) {
  return Guard([&]() -> absl::Status {
    const auto& c = *static_cast<Client*>(client);
    if (c->value->addressable_devices().empty()) return Invalid("Client has no addressable device");
    auto stats = c->value->addressable_devices()[0]->GetAllocatorStats();
    if (!stats.ok() && !absl::IsUnimplemented(stats.status())) return stats.status();
    *out = stats.ok() ? stats->bytes_in_use : -1;
    return absl::OkStatus();
  });
}
absl::StatusOr<Buffer> Borrow(void* handle) {
  auto* slot = static_cast<BufferSlot*>(handle);
  std::lock_guard<std::mutex> lock(slot->mutex);
  if (!slot->buffer) return Invalid("Buffer has been released");
  ++slot->buffer->references;
  return Buffer(slot->buffer.get());
}
int BufferRetain(void* handle, void** out) {
  return Guard([&]() -> absl::Status {
    TRY(buffer, Borrow(handle));
    *out = new BufferSlot(std::move(buffer));
    return absl::OkStatus();
  });
}
void BufferRelease(void* handle) {
  auto* slot = static_cast<BufferSlot*>(handle);
  Buffer dropped;
  std::lock_guard<std::mutex> lock(slot->mutex);
  dropped.swap(slot->buffer);
}
int64_t BufferReferenceCount(void* handle) {
  auto* slot = static_cast<BufferSlot*>(handle);
  std::lock_guard<std::mutex> lock(slot->mutex);
  return slot->buffer ? slot->buffer->references.load() : 0;
}
int BufferDonatedParameter(void* handle, int* parameter) {
  return Guard([&]() -> absl::Status {
    TRY(buffer, Borrow(handle));
    *parameter = buffer->donated_parameter;
    return absl::OkStatus();
  });
}
int BufferCreate(void* client, int device, const ox_shape* s, const void* data,
                 size_t bytes, void** out) {
  return Guard([&]() -> absl::Status {
    TRY(shape, Shape(*s));
    if (bytes != static_cast<size_t>(xla::ShapeUtil::ByteSizeOf(shape)))
      return Invalid("Host data size does not match its shape");
    const auto& c = *static_cast<Client*>(client);
    TRY(submission, c->Begin());
    if (device < 0 || device >= c->value->addressable_device_count())
      return Invalid("Local device index out of range");
    TRY(memory, c->value->addressable_devices()[device]->default_memory_space());
    TRY(buffer, c->value->BufferFromHostBuffer(data, shape.element_type(), shape.dimensions(),
        std::nullopt, xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
        nullptr, memory, nullptr));
    *out = new BufferSlot(Buffer(new Storage(c, std::move(buffer))));
    return absl::OkStatus();
  });
}
int BufferDevice(void* handle, int* out) {
  return Guard([&]() -> absl::Status {
    TRY(buffer, Borrow(handle));
    auto devices = buffer->client->value->addressable_devices();
    auto it = std::find(devices.begin(), devices.end(), buffer->value->device());
    if (it == devices.end()) return Invalid("Buffer is not on an addressable device");
    *out = it - devices.begin();
    return absl::OkStatus();
  });
}
int BufferShape(void* handle, ox_shape* out) {
  return Guard([&]() -> absl::Status {
    TRY(buffer, Borrow(handle));
    // on_device_shape() lazily initializes a shared cache and serializes
    // the layout through PJRT's C API. Only the logical shape crosses the ABI.
    const auto& value = *buffer->value;
    return ExportShape(xla::Shape(value.element_type(), value.dimensions(),
                                  value.is_dynamic_dimension()), out);
  });
}
int BufferAwaitReady(void* handle) {
  return Guard([&]() -> absl::Status {
    TRY(buffer, Borrow(handle));
    if (buffer->completion) CHECK_STATUS(buffer->completion->Await());
    return buffer->value->GetReadyFuture().Await();
  });
}
int BufferCopy(void* handle, void* data, size_t bytes) {
  return Guard([&]() -> absl::Status {
    TRY(buffer, Borrow(handle));
    if (buffer->completion) CHECK_STATUS(buffer->completion->Await());
    // Request the Bigarray's dense row-major layout. PJRT handles any device
    // permutation and unpacks sub-byte elements into one byte per element.
    auto& value = *buffer->value;
    TRY(shape, xla::ShapeUtil::MakeValidatedShape(value.element_type(), value.dimensions()));
    if (!shape.IsArray() || value.has_dynamic_dimensions())
      return Invalid("Only static array buffers can be copied");
    if (bytes != static_cast<size_t>(xla::ShapeUtil::ByteSizeOf(shape)))
      return Invalid("Output size mismatch");
    if (bytes && !data) return Invalid("Missing output storage");
    // A null pointer means a size query in the PJRT C API. Even an empty
    // transfer must wait for the producer and propagate its errors.
    char empty;
    xla::MutableBorrowingLiteral destination(bytes ? static_cast<char*>(data) : &empty, shape);
    return value.ToLiteralSync(&destination);
  });
}
int BuilderCreate(const char* name, void** out) {
  return Guard([&]() -> absl::Status {
    *out = new BuilderRef(std::make_shared<Builder>(name));
    return absl::OkStatus();
  });
}
int Parameter(void* builder, int64_t index, const ox_shape* s, const char* name, void** out) {
  return Guard([&]() -> absl::Status {
    const auto& b = *static_cast<BuilderRef*>(builder);
    CHECK_STATUS(Active(b));
    if (index < 0) return Invalid("Negative parameter index");
    TRY(shape, Shape(*s));
    auto status = SaveOp(b, xla::Parameter(&b->value, index, shape, name), out);
    if (status.ok()) {
      ++b->parameter_count;
      if (index > b->max_parameter) b->max_parameter = index;
    }
    return status;
  });
}
int Constant(void* builder, const ox_shape* s, const void* data, size_t bytes, void** out) {
  return Guard([&]() -> absl::Status {
    const auto& b = *static_cast<BuilderRef*>(builder);
    CHECK_STATUS(Active(b));
    TRY(shape, Shape(*s));
    if (bytes != static_cast<size_t>(xla::ShapeUtil::ByteSizeOf(shape))) return Invalid("Constant size mismatch");
    auto literal = xla::Literal::CreateFromShape(shape);
    if (bytes) std::memcpy(literal.untyped_data(), data, bytes);
    return SaveOp(b, xla::ConstantLiteral(&b->value, literal), out);
  });
}
int Binary(int operation, void* lhs, void* rhs, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(lhs);
    auto& b = *static_cast<Op*>(rhs);
    if (a.builder != b.builder) return Invalid("Operands belong to different builders");
    CHECK_STATUS(Active(a.builder));
    xla::XlaOp value;
    switch (operation) {
      case OX_ADD: value = xla::Add(a.value, b.value); break;
      case OX_SUB: value = xla::Sub(a.value, b.value); break;
      case OX_MUL: value = xla::Mul(a.value, b.value); break;
      case OX_DIV: value = xla::Div(a.value, b.value); break;
      case OX_MIN: value = xla::Min(a.value, b.value); break;
      case OX_MAX: value = xla::Max(a.value, b.value); break;
      case OX_EQ: value = xla::Eq(a.value, b.value); break;
      case OX_NE: value = xla::Ne(a.value, b.value); break;
      case OX_LT: value = xla::Lt(a.value, b.value); break;
      case OX_LE: value = xla::Le(a.value, b.value); break;
      case OX_GT: value = xla::Gt(a.value, b.value); break;
      case OX_GE: value = xla::Ge(a.value, b.value); break;
      case OX_AND: value = xla::And(a.value, b.value); break;
      case OX_OR: value = xla::Or(a.value, b.value); break;
      case OX_XOR: value = xla::Xor(a.value, b.value); break;
      case OX_POW: value = xla::Pow(a.value, b.value); break;
      default: return Invalid("Unknown binary operation");
    }
    return SaveOp(a.builder, value, out);
  });
}
int Dot(int precision, int mode, int f32_output, void* lhs, void* rhs, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(lhs);
    auto& b = *static_cast<Op*>(rhs);
    if (a.builder != b.builder) return Invalid("Operands belong to different builders");
    CHECK_STATUS(Active(a.builder));

    xla::PrecisionConfig config;
    xla::PrecisionConfig::Precision level;
    switch (precision) {
      case OX_DEFAULT: level = xla::PrecisionConfig::DEFAULT; break;
      case OX_HIGH: level = xla::PrecisionConfig::HIGH; break;
      case OX_HIGHEST: level = xla::PrecisionConfig::HIGHEST; break;
      default: return Invalid("Unknown dot precision");
    }
    config.add_operand_precision(level);
    config.add_operand_precision(level);

    TRY(left, a.builder->value.GetShape(a.value));
    TRY(right, b.builder->value.GetShape(b.value));
    std::optional<xla::PrimitiveType> output;
    if (f32_output) {
      if (left.element_type() != xla::BF16 || right.element_type() != xla::BF16)
        return Invalid("matmul_f32 expects two BF16 operands");
      output = xla::F32;
    }
    const int left_rank = left.dimensions().size();
    const int right_rank = right.dimensions().size();
    switch (mode) {
      case OX_DOT_PLAIN:
        return SaveOp(a.builder, xla::Dot(a.value, b.value, &config, output), out);
      case OX_DOT_SHARED_RHS: {
        // Keep the leading batch/sequence axes of [lhs] intact instead of
        // broadcasting [rhs] or flattening to 2D, so XLA layout assignment
        // preserves row-major layouts across shared linear projections.
        if (left_rank < 3 || right_rank < 1 || right_rank > 2)
          return Invalid("Shared-RHS dot requires rank >= 3 on lhs and rank 1 or 2 on rhs");
        xla::DotDimensionNumbers dims;
        dims.add_lhs_contracting_dimensions(left_rank - 1);
        dims.add_rhs_contracting_dimensions(0);
        return SaveOp(
            a.builder, xla::DotGeneral(a.value, b.value, dims, &config, output), out);
      }
      case OX_DOT_BATCHED: {
        // The OCaml side already broadcast both operands to the same batch shape.
        if (left_rank < 3 || left_rank != right_rank)
          return Invalid("Batched matrix multiplication requires matching ranks of at least three");
        xla::DotDimensionNumbers dims;
        for (int i = 0; i < left_rank - 2; ++i) {
          dims.add_lhs_batch_dimensions(i);
          dims.add_rhs_batch_dimensions(i);
        }
        dims.add_lhs_contracting_dimensions(left_rank - 1);
        dims.add_rhs_contracting_dimensions(left_rank - 2);
        return SaveOp(
            a.builder, xla::DotGeneral(a.value, b.value, dims, &config, output), out);
      }
      default:
        return Invalid("Unknown dot mode");
    }
  });
}
int ReplicaId(void* builder, void** out) {
  return Guard([&]() -> absl::Status {
    const auto& b = *static_cast<BuilderRef*>(builder);
    CHECK_STATUS(Active(b));
    auto id = xla::ReplicaId(&b->value);
    return SaveOp(b, xla::ConvertElementType(id, xla::S64), out);
  });
}
int CollectivePermute(void* operand, const int64_t* targets, int replicas, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    std::vector<std::pair<int64_t, int64_t>> pairs;
    std::vector<bool> used(replicas);
    for (int i = 0; i < replicas; ++i) {
      const int64_t target = targets[i];
      if (target == INT64_MIN) continue;
      if (target < 0 || target >= replicas) return Invalid("Replica target out of range");
      if (used[target]) return Invalid("Duplicate replica target");
      used[target] = true;
      pairs.emplace_back(i, target);
    }
    CHECK_STATUS(RequireReplicas(a.builder, replicas));
    auto value = pairs.empty() ? xla::ZerosLike(a.value) : xla::CollectivePermute(a.value, pairs);
    return SaveOp(a.builder, value, out);
  });
}
absl::StatusOr<xla::XlaComputation> ScalarAdd(xla::PrimitiveType type) {
  xla::XlaBuilder add("add");
  auto scalar = xla::ShapeUtil::MakeShape(type, {});
  auto left = xla::Parameter(&add, 0, scalar, "left");
  auto right = xla::Parameter(&add, 1, scalar, "right");
  return add.Build(xla::Add(left, right));
}
int Collective(int operation, void* operand, int axis, int concat_axis,
               const ox_replica_groups* groups, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    TRY(shape, a.builder->value.GetShape(a.value));
    int replicas = groups->replicas, size = groups->group_size;
    bool global_sum = operation == OX_ALL_REDUCE_SUM && !groups->members;
    if (!global_sum && (size <= 0 || replicas <= 0 || replicas % size != 0))
      return Invalid("Invalid collective group size");
    std::vector<xla::ReplicaGroup> layout;
    if (groups->members) {
      layout.resize(replicas / size);
      for (int i = 0; i < replicas; ++i)
        layout[i / size].add_replica_ids(groups->members[i]);
    }
    if (operation == OX_REPLICA_RANK) {
      if (!groups->members) return Invalid("Replica rank requires explicit groups");
      CHECK_STATUS(RequireReplicas(a.builder, replicas));
      std::vector<int64_t> ranks(replicas);
      for (int i = 0; i < replicas; ++i) ranks.at(groups->members[i]) = i % size;
      auto table = xla::ConstantR1<int64_t>(&a.builder->value, ranks);
      auto rank = xla::DynamicSlice(table, {a.value}, {1});
      return SaveOp(a.builder, xla::Reshape(rank, {}), out);
    }
    if (operation != OX_ALL_REDUCE_SUM && (axis < 0 || axis >= shape.dimensions_size()))
      return Invalid("Invalid collective axis");
    if (operation == OX_ALL_TO_ALL) {
      if (concat_axis < 0 || concat_axis >= shape.dimensions_size() ||
          shape.dimensions(axis) % size != 0)
        return Invalid("Invalid all-to-all dimensions");
      CHECK_STATUS(RequireReplicas(a.builder, replicas));
      if (size == 1) return SaveOp(a.builder, a.value, out);
      if (xla::ShapeUtil::IsZeroElementArray(shape)) {
        auto dims = shape.dimensions();
        std::vector<int64_t> result(dims.begin(), dims.end());
        result[axis] /= size;
        result[concat_axis] *= size;
        return SaveOp(a.builder, xla::Reshape(a.value, result), out);
      }
      return SaveOp(a.builder, xla::AllToAll(a.value, axis, concat_axis, size, layout), out);
    }
    if (operation == OX_ALL_GATHER) {
      CHECK_STATUS(RequireReplicas(a.builder, replicas));
      // The verifier infers group size from the ratio of output and input widths.
      auto value = shape.dimensions(axis) == 0 || size == 1
          ? a.value : xla::AllGather(a.value, axis, size, layout);
      return SaveOp(a.builder, value, out);
    }
    if (operation != OX_ALL_REDUCE_SUM && operation != OX_REDUCE_SCATTER_SUM)
      return Invalid("Unknown collective operation");
    if (shape.element_type() == xla::PRED)
      return Invalid(operation == OX_ALL_REDUCE_SUM
          ? "All-reduce sum requires a numeric operand"
          : "Reduce-scatter sum requires a numeric operand");
    if (operation == OX_REDUCE_SCATTER_SUM && shape.dimensions(axis) % size != 0)
      return Invalid(groups->members
          ? "Reduce-scatter dimension must be divisible by the group size"
          : "Reduce-scatter dimension must be divisible by the replica count");
    CHECK_STATUS(RequireReplicas(a.builder, replicas));
    if (size == 1 || (operation == OX_REDUCE_SCATTER_SUM && shape.dimensions(axis) == 0))
      return SaveOp(a.builder, a.value, out);
    TRY(add, ScalarAdd(shape.element_type()));
    auto value = operation == OX_ALL_REDUCE_SUM
        ? xla::AllReduce(a.value, add, layout)
        : xla::ReduceScatter(a.value, add, axis, size, layout);
    return SaveOp(a.builder, value, out);
  });
}
// Narrow values stay inside the graph. Host buffers use the regular F32 API.
xla::XlaOp Narrow(xla::XlaOp x, xla::PrimitiveType type) {
  auto bound = xla::ConvertElementType(xla::MaxFiniteValue(x.builder(), type), xla::F32);
  return xla::ConvertElementType(xla::Clamp(xla::Neg(bound), x, bound), type);
}

template <bool packed>
int Nvfp4Dot(void* lhs, void* rhs, void* lhs_scales, void* rhs_scales,
             void* scale, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(lhs);
    auto& b = *static_cast<Op*>(rhs);
    auto& sa = *static_cast<Op*>(lhs_scales);
    auto& sb = *static_cast<Op*>(rhs_scales);
    auto& alpha = *static_cast<Op*>(scale);
    for (auto* op : {&b, &sa, &sb, &alpha}) {
      if (op->builder != a.builder)
        return Invalid("NVFP4 operands belong to different builders");
    }
    CHECK_STATUS(Active(a.builder));
    auto& builder = a.builder->value;
    TRY(left, builder.GetShape(a.value));
    TRY(right, builder.GetShape(b.value));
    TRY(sl, builder.GetShape(sa.value));
    TRY(sr, builder.GetShape(sb.value));
    TRY(global, builder.GetShape(alpha.value));
    for (const auto* shape : {&left, &right}) {
      if (shape->element_type() != (packed ? xla::U8 : xla::F32) ||
          shape->dimensions().size() != 2) {
        return Invalid(packed ? "Packed NVFP4 inputs must be U8 matrices"
                              : "NVFP4 inputs must be F32 matrices");
      }
    }
    for (const auto* shape : {&sl, &sr}) {
      if (shape->element_type() != xla::F32 || shape->dimensions().size() != 2)
        return Invalid("NVFP4 block scales must be F32 matrices");
    }
    if (global.element_type() != xla::F32 || !global.dimensions().empty())
      return Invalid("NVFP4 global scale must be an F32 scalar");
    int64_t m = left.dimensions(0), n = right.dimensions(0);
    int64_t width = left.dimensions(1);
    if (m == 0 || n == 0 || width == 0 || width % (packed ? 16 : 32) ||
        right.dimensions(1) != width) {
      return Invalid(packed ? "Packed NVFP4 needs equal nonempty row sizes divisible by 16 bytes"
                            : "NVFP4 needs nonempty matrices with the same width divisible by 32");
    }
    if (packed && width > std::numeric_limits<int64_t>::max() / 2)
      return Invalid("Packed NVFP4 row size is too large");
    int64_t k = packed ? width * 2 : width;
    if (sl.dimensions(0) != m || sr.dimensions(0) != n ||
        sl.dimensions(1) != k / 16 || sr.dimensions(1) != k / 16)
      return Invalid("NVFP4 needs one scale per 16 values of each row");
    auto shape = xla::ShapeUtil::MakeShape(xla::F32, {m, n});
    auto values = [k](xla::XlaOp x, int64_t rows) {
      if constexpr (!packed) return Narrow(x, xla::F4E2M1FN);
      // The low nibble holds the even column. With a contiguous row-major
      // layout the conversion is a bitcast, so CUDA needs no packing kernel.
      return xla::Reshape(xla::BitcastConvertType(x, xla::F4E2M1FN), {rows, k});
    };
    // XLA checks both operand layouts before choosing the cuDNN path. A
    // transposed producer can otherwise leave a column-major weight here,
    // causing XLA to unpack both operands and multiply them in F32.
    auto dot = xla::CustomCallWithLayout(
        &builder, "__op$block_scaled_dot",
        {values(a.value, m), values(b.value, n),
         Narrow(sa.value, xla::F8E4M3FN), Narrow(sb.value, xla::F8E4M3FN), alpha.value},
        shape,
        {xla::ShapeUtil::MakeShape(xla::F4E2M1FN, {m, k}),
         xla::ShapeUtil::MakeShape(xla::F4E2M1FN, {n, k}),
         xla::ShapeUtil::MakeShape(xla::F8E4M3FN, {m, k / 16}),
         xla::ShapeUtil::MakeShape(xla::F8E4M3FN, {n, k / 16}), global});
    return SaveOp(a.builder, dot, out);
  });
}

int RaggedDot(int mode, void* sizes, void* lhs, void* rhs, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(lhs);
    auto& b = *static_cast<Op*>(rhs);
    auto& groups = *static_cast<Op*>(sizes);
    if (a.builder != b.builder || a.builder != groups.builder)
      return Invalid("Ragged dot operands belong to different builders");
    CHECK_STATUS(Active(a.builder));
    xla::RaggedDotDimensionNumbers dims;
    dims.add_lhs_ragged_dimensions(0);
    auto* dot = dims.mutable_dot_dimension_numbers();
    switch (mode) {
      case OX_GROUPED_MATMUL:
      case OX_GROUPED_MATMUL_TRANSPOSED:
        // The leading dimension of rhs chooses a matrix for a run of rows.
        dims.add_rhs_group_dimensions(0);
        dot->add_lhs_contracting_dimensions(1);
        dot->add_rhs_contracting_dimensions(mode == OX_GROUPED_MATMUL ? 1 : 2);
        break;
      case OX_GROUPED_OUTER_SUM:
        // Contract within each run, retaining one result matrix per group.
        dot->add_lhs_contracting_dimensions(0);
        dot->add_rhs_contracting_dimensions(0);
        break;
      default: return Invalid("Unknown ragged dot mode");
    }
    a.builder->uses_ragged_dot = true;
    return SaveOp(a.builder, xla::RaggedDot(a.value, b.value, groups.value, dims), out);
  });
}

int Unary(int operation, void* operand, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    xla::XlaOp value;
    switch (operation) {
      case OX_NEG: value = xla::Neg(a.value); break;
      case OX_EXP: value = xla::Exp(a.value); break;
      case OX_LOG: value = xla::Log(a.value); break;
      case OX_TANH: value = xla::Tanh(a.value); break;
      case OX_SQRT: value = xla::Sqrt(a.value); break;
      case OX_ABS: value = xla::Abs(a.value); break;
      case OX_SIN: value = xla::Sin(a.value); break;
      case OX_COS: value = xla::Cos(a.value); break;
      case OX_NOT: value = xla::Not(a.value); break;
      case OX_EXPM1: value = xla::Expm1(a.value); break;
      case OX_LOG1P: value = xla::Log1p(a.value); break;
      case OX_RSQRT: value = xla::Rsqrt(a.value); break;
      case OX_ERF: value = xla::Erf(a.value); break;
      case OX_ZEROS_LIKE: value = xla::ZerosLike(a.value); break;
      case OX_OPTIMIZATION_BARRIER: value = xla::OptimizationBarrier(a.value); break;
      case OX_ONES_LIKE: value = xla::FullLike(a.value, 1); break;
      case OX_DECODE_F8E4M3FN: {
        TRY(shape, a.builder->value.GetShape(a.value));
        if (shape.element_type() != xla::U8) return Invalid("E4M3FN decoding expects U8");
        auto encoded = xla::BitcastConvertType(a.value, xla::F8E4M3FN);
        value = xla::ConvertElementType(encoded, xla::F32);
        break;
      }
      case OX_ROUND_F4E2M1FN:
      case OX_ROUND_F8E4M3FN:
      case OX_ROUND_F8E5M2: {
        TRY(shape, a.builder->value.GetShape(a.value));
        if (shape.element_type() != xla::F32) return Invalid("Rounding expects F32");
        auto type = xla::F8E4M3FN;
        if (operation == OX_ROUND_F4E2M1FN) type = xla::F4E2M1FN;
        if (operation == OX_ROUND_F8E5M2) type = xla::F8E5M2;
        value = xla::ConvertElementType(Narrow(a.value, type), xla::F32);
        break;
      }
      default: return Invalid("Unknown unary operation");
    }
    return SaveOp(a.builder, value, out);
  });
}
int Select(void* mask, void* when_true, void* when_false, void** out) {
  return Guard([&]() -> absl::Status {
    auto& p = *static_cast<Op*>(mask);
    auto& a = *static_cast<Op*>(when_true);
    auto& b = *static_cast<Op*>(when_false);
    if (p.builder != a.builder || p.builder != b.builder)
      return Invalid("Select operands belong to different builders");
    CHECK_STATUS(Active(p.builder));
    return SaveOp(p.builder, xla::Select(p.value, a.value, b.value), out);
  });
}
int Slice(void* operand, int rank, const int64_t* starts, const int64_t* limits,
          const int64_t* strides, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    const size_t n = static_cast<size_t>(rank);
    return SaveOp(a.builder, xla::Slice(a.value, {starts, n}, {limits, n}, {strides, n}), out);
  });
}
int DynamicUpdateSlice(void* operand, void* update, void* const* starts, int count,
                       void** out) {
  return Guard([&]() -> absl::Status {
    auto& x = *static_cast<Op*>(operand);
    auto& patch = *static_cast<Op*>(update);
    if (x.builder != patch.builder) return Invalid("Slice update belongs to another builder");
    CHECK_STATUS(Active(x.builder));
    TRY(shape, x.builder->value.GetShape(x.value));
    TRY(region, x.builder->value.GetShape(patch.value));
    if (shape.element_type() != region.element_type() ||
        shape.dimensions().size() != region.dimensions().size() ||
        static_cast<int>(shape.dimensions().size()) != count)
      return Invalid("Slice update must match the operand type and rank with one start per axis");
    std::vector<xla::XlaOp> indices;
    xla::PrimitiveType type = xla::PRIMITIVE_TYPE_INVALID;
    for (int i = 0; i < count; ++i) {
      if (region.dimensions(i) > shape.dimensions(i)) return Invalid("Slice update is too large");
      auto& index = *static_cast<Op*>(starts[i]);
      if (index.builder != x.builder) return Invalid("Slice start belongs to another builder");
      TRY(s, x.builder->value.GetShape(index.value));
      if (i == 0) type = s.element_type();
      if (!xla::ShapeUtil::IsScalarWithElementType(s, type) ||
          (type != xla::S8 && type != xla::S16 && type != xla::S32 && type != xla::S64))
        return Invalid("Slice starts must be scalar integers of one signed type");
      indices.push_back(index.value);
    }
    return SaveOp(x.builder, xla::DynamicUpdateSlice(x.value, patch.value, indices), out);
  });
}
int Iota(void* builder, const ox_shape* s, int axis, void** out) {
  return Guard([&]() -> absl::Status {
    const auto& b = *static_cast<BuilderRef*>(builder);
    CHECK_STATUS(Active(b));
    TRY(shape, Shape(*s));
    if (axis < 0 || axis >= s->rank) return Invalid("Iota axis out of range");
    if (shape.element_type() == xla::PRED) return Invalid("Iota requires a numeric type");
    return SaveOp(b, xla::Iota(&b->value, shape, axis), out);
  });
}
int Argsort(void* operand, int axis, int descending, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    TRY(shape, a.builder->value.GetShape(a.value));
    if (axis < 0 || axis >= shape.dimensions().size()) return Invalid("Argsort axis out of range");
    auto type = shape.element_type();
    if (type == xla::PRED) return Invalid("Argsort requires a numeric type");
    auto index_shape = xla::ShapeUtil::ChangeElementType(shape, xla::S64);
    auto indices = xla::Iota(&a.builder->value, index_shape, axis);
    if (shape.dimensions(axis) <= 1) return SaveOp(a.builder, indices, out);

    // The comparator takes a pair of values per operand. Stable sort preserves
    // the iota order for ties, including signed zeros and distinct NaN payloads.
    xla::XlaBuilder compare("argsort");
    auto scalar = xla::ShapeUtil::MakeShape(type, {});
    auto lhs = xla::Parameter(&compare, 0, scalar, "lhs");
    auto rhs = xla::Parameter(&compare, 1, scalar, "rhs");
    auto index = xla::ShapeUtil::MakeShape(xla::S64, {});
    xla::Parameter(&compare, 2, index, "lhs_index");
    xla::Parameter(&compare, 3, index, "rhs_index");
    auto direction = descending ? xla::ComparisonDirection::kGt : xla::ComparisonDirection::kLt;
    auto order = xla::primitive_util::IsFloatingPointType(type)
                     ? xla::ComparisonOrder::kWeak : xla::ComparisonOrder::kTotal;
    TRY(comparator, compare.Build(xla::Compare(lhs, rhs, {}, direction, order)));
    auto sorted = xla::Sort({a.value, indices}, comparator, axis, /*is_stable=*/true);
    return SaveOp(a.builder, xla::GetTupleElement(sorted, 1), out);
  });
}
int Gather(void* operand, int axis, void* indices, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    auto& i = *static_cast<Op*>(indices);
    if (a.builder != i.builder) return Invalid("Gather operands belong to different builders");
    CHECK_STATUS(Active(a.builder));
    TRY(shape, a.builder->value.GetShape(a.value));
    const int rank = shape.dimensions().size();
    if (axis < 0 || axis >= rank) return Invalid("Gather axis out of range");
    // Each scalar index selects one slice. Collapse its singleton dimension
    // so the index vector replaces the selected axis in the result.
    xla::GatherDimensionNumbers dims;
    dims.set_index_vector_dim(1);
    dims.add_start_index_map(axis);
    dims.add_collapsed_slice_dims(axis);
    std::vector<int64_t> sizes(shape.dimensions().begin(), shape.dimensions().end());
    if (sizes[axis] != 0) sizes[axis] = 1;
    for (int d = 0; d < rank; ++d) {
      if (d != axis) dims.add_offset_dims(d);
    }
    return SaveOp(a.builder, xla::Gather(a.value, i.value, dims, sizes), out);
  });
}
int IndexAdd(void* operand, int axis, void* indices, void* updates, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    auto& i = *static_cast<Op*>(indices);
    auto& u = *static_cast<Op*>(updates);
    if (a.builder != i.builder || a.builder != u.builder)
      return Invalid("Index add operands belong to different builders");
    CHECK_STATUS(Active(a.builder));
    TRY(shape, a.builder->value.GetShape(a.value));
    const int rank = shape.dimensions().size();
    if (axis < 0 || axis >= rank) return Invalid("Index add axis out of range");
    TRY(index_shape, a.builder->value.GetShape(i.value));
    if (index_shape.dimensions(0) == 0) return SaveOp(a.builder, a.value, out);
    // The index vector enumerates slices along one axis. All other
    // dimensions form the update window, in the same order as the input.
    xla::ScatterDimensionNumbers dims;
    dims.set_index_vector_dim(1);
    dims.add_scatter_dims_to_operand_dims(axis);
    dims.add_inserted_window_dims(axis);
    for (int d = 0; d < rank; ++d) {
      if (d != axis) dims.add_update_window_dims(d);
    }
    TRY(computation, ScalarAdd(shape.element_type()));
    return SaveOp(a.builder, xla::Scatter(a.value, i.value, u.value, computation, dims), out);
  });
}
int Concatenate(void* const* operands, int count, int axis, void** out) {
  return Guard([&]() -> absl::Status {
    if (count < 1) return Invalid("Concatenation needs at least one operand");
    auto& builder = static_cast<Op*>(operands[0])->builder;
    CHECK_STATUS(Active(builder));
    std::vector<xla::XlaOp> values;
    values.reserve(count);
    for (int i = 0; i < count; ++i) {
      auto& op = *static_cast<Op*>(operands[i]);
      if (op.builder != builder) return Invalid("Concatenation operands belong to different builders");
      values.push_back(op.value);
    }
    return SaveOp(builder, xla::ConcatInDim(&builder->value, values, axis), out);
  });
}
int Reshape(void* operand, int rank, const int64_t* dims, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    return SaveOp(a.builder, xla::Reshape(a.value, {dims, static_cast<size_t>(rank)}), out);
  });
}
int Transpose(void* operand, int rank, const int64_t* dims, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    return SaveOp(a.builder, xla::Transpose(a.value, {dims, static_cast<size_t>(rank)}), out);
  });
}
int Broadcast(void* operand, int rank, const int64_t* dims, int count, const int64_t* axes, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    return SaveOp(a.builder, xla::BroadcastInDim(a.value, {dims, static_cast<size_t>(rank)},
        {axes, static_cast<size_t>(count)}), out);
  });
}
int Reduce(int operation, void* operand, int count, const int64_t* axes, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    TRY(shape, a.builder->value.GetShape(a.value));
    auto type = shape.element_type();
    auto* builder = &a.builder->value;
    auto scalar = xla::ShapeUtil::MakeShape(type, {});
    xla::XlaBuilder reducer(operation == OX_REDUCE_SUM ? "sum" : "reducer");
    auto left = xla::Parameter(&reducer, 0, scalar, "left");
    auto right = xla::Parameter(&reducer, 1, scalar, "right");
    xla::XlaOp init, combine;
    switch (operation) {
      case OX_REDUCE_MEAN:
      case OX_REDUCE_SUM:
        init = xla::Zero(builder, type);
        combine = xla::Add(left, right);
        break;
      case OX_REDUCE_PROD:
        init = xla::One(builder, type);
        combine = xla::Mul(left, right);
        break;
      case OX_REDUCE_MIN:
        init = xla::MaxValue(builder, type);
        combine = xla::Min(left, right);
        break;
      case OX_REDUCE_MAX:
        init = xla::MinValue(builder, type);
        combine = xla::Max(left, right);
        break;
      case OX_REDUCE_ALL:
        init = xla::One(builder, type);
        combine = xla::And(left, right);
        break;
      case OX_REDUCE_ANY:
        init = xla::Zero(builder, type);
        combine = xla::Or(left, right);
        break;
      default:
        return Invalid("Unknown reduction");
    }
    TRY(computation, reducer.Build(combine));
    auto result = xla::Reduce(a.value, init, computation, {axes, static_cast<size_t>(count)});
    if (operation == OX_REDUCE_MEAN) {
      double elements = 1;
      for (int i = 0; i < count; ++i) {
        if (axes[i] < 0 || axes[i] >= shape.dimensions_size()) return Invalid("Invalid mean axis");
        elements *= shape.dimensions(axes[i]);
      }
      result = xla::Div(result, xla::ScalarLike(result, elements));
    }
    return SaveOp(a.builder, result, out);
  });
}
int Convert(void* operand, int dtype, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    if (Type(dtype) == xla::PRIMITIVE_TYPE_INVALID) return Invalid("Unsupported element type");
    return SaveOp(a.builder, xla::ConvertElementType(a.value, Type(dtype)), out);
  });
}
int Bitcast(void* operand, int dtype, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    auto t = Type(dtype);
    if (t == xla::PRIMITIVE_TYPE_INVALID) return Invalid("Unsupported element type");
    TRY(shape, a.builder->value.GetShape(a.value));
    if (!shape.IsArray()) return Invalid("Expected an array to bitcast");
    if (xla::primitive_util::BitWidth(t) !=
        xla::primitive_util::BitWidth(shape.element_type()))
      return Invalid("Bitcast element widths must match");
    return SaveOp(a.builder, xla::BitcastConvertType(a.value, t), out);
  });
}
int OpShape(void* operand, ox_shape* out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    TRY(shape, a.builder->value.GetShape(a.value));
    return ExportShape(shape, out);
  });
}
absl::Status CheckAliases(const std::vector<xla::Shape>& parameters,
                          const xla::Shape& result, const ox_alias* aliases,
                          int alias_count) {
  const int outputs = result.IsTuple() ? result.tuple_shapes_size() : 1;
  std::vector<bool> used_parameters(parameters.size()), used_outputs(outputs);
  for (int i = 0; i < alias_count; ++i) {
    const auto [p, o] = aliases[i];
    if (p < 0 || p >= static_cast<int64_t>(parameters.size()) || o < 0 || o >= outputs)
      return Invalid("Alias parameter or output index out of range");
    if (used_parameters[p] || used_outputs[o])
      return Invalid("A parameter or output cannot have multiple aliases");
    const auto& output = result.IsTuple() ? result.tuple_shapes(o) : result;
    if (!xla::ShapeUtil::Compatible(parameters[p], output))
      return Invalid("Alias parameter and output must have the same type and dimensions");
    used_parameters[p] = used_outputs[o] = true;
  }
  return absl::OkStatus();
}

int ComputationBuild(void* const* roots, int count, int tuple,
                     const ox_alias* aliases, int alias_count, void** out) {
  return Guard([&]() -> absl::Status {
    if (count < 1 || (!tuple && count != 1)) return Invalid("A computation needs at least one root");
    const auto& b = static_cast<Op*>(roots[0])->builder;
    CHECK_STATUS(Active(b));
    if (b->max_parameter != b->parameter_count - 1)
      return Invalid("Parameter indices must be contiguous starting at zero");
    std::vector<xla::XlaOp> values;
    for (int i = 0; i < count; ++i) {
      auto& op = *static_cast<Op*>(roots[i]);
      if (op.builder != b) return Invalid("Roots belong to different builders");
      values.push_back(op.value);
    }
    auto root = tuple ? xla::Tuple(&b->value, values) : values[0];
    std::vector<ox_alias> checked;
    if (alias_count) {
      TRY(shape, b->value.GetProgramShape(root));
      CHECK_STATUS(CheckAliases(shape.parameters(), shape.result(), aliases, alias_count));
      checked.assign(aliases, aliases + alias_count);
      // Validate every pair before changing the builder. The default is
      // may-alias, so PJRT can protect a borrowed input by copying it.
      for (const auto& [p, o] : checked) {
        if (tuple) b->value.SetUpAlias({o}, p, {});
        else b->value.SetUpAlias({}, p, {});
      }
    }
    TRY(computation, b->value.Build(root));
    b->built = true;
    *out = new Computation(std::move(computation), std::move(checked),
                           b->required_replicas, b->uses_ragged_dot);
    return absl::OkStatus();
  });
}
// XLA control flow takes one operand per branch. Adapt the existing flat
// computations by unpacking one tuple parameter and calling them unmodified.
struct Wrapped {
  xla::XlaComputation callee;
  xla::Shape input;
  xla::Shape output;
  std::vector<xla::XlaOp> operands;
};

absl::StatusOr<Wrapped> Wrap(const BuilderRef& builder, const char* name,
                             const ox_branch& branch) {
  const auto* computation = static_cast<Computation*>(branch.computation);
  if (!computation->aliases.empty()) return Invalid("Only top-level computations can alias outputs");
  TRY(shape, computation->value.GetProgramShape());
  if (shape.parameters_size() != branch.count)
    return Invalid("Control-flow argument count does not match the parameter count");
  std::vector<xla::XlaOp> operands;
  std::vector<xla::Shape> types;
  for (int i = 0; i < branch.count; ++i) {
    auto& operand = *static_cast<Op*>(branch.operands[i]);
    if (operand.builder != builder) return Invalid("Control-flow operands belong to different builders");
    TRY(actual, builder->value.GetShape(operand.value));
    if (!xla::ShapeUtil::Compatible(shape.parameters(i), actual))
      return Invalid("Control-flow operand shape differs from its parameter");
    operands.push_back(operand.value);
    types.push_back(std::move(actual));
  }
  auto input = xla::ShapeUtil::MakeTupleShape(types);
  xla::XlaBuilder wrapper(name);
  auto tuple = xla::Parameter(&wrapper, 0, input, "args");
  std::vector<xla::XlaOp> args;
  for (int i = 0; i < branch.count; ++i) args.push_back(xla::GetTupleElement(tuple, i));
  TRY(callee, wrapper.Build(xla::Call(&wrapper, computation->value, args)));
  CHECK_STATUS(RequireReplicas(builder, computation->required_replicas));
  builder->uses_ragged_dot |= computation->uses_ragged_dot;
  return Wrapped{std::move(callee), std::move(input), shape.result(), std::move(operands)};
}

absl::Status Unpack(const BuilderRef& builder, xla::XlaOp tuple, int count, void** out) {
  TRY(shape, builder->value.GetShape(tuple));
  if (!shape.IsTuple() || shape.tuple_shapes_size() != count)
    return Invalid("Unexpected result tuple size");
  // Publish no handles until every result has been checked and allocated.
  std::vector<std::unique_ptr<Op>> results;
  results.reserve(count);
  for (int i = 0; i < count; ++i) {
    auto item = xla::GetTupleElement(tuple, i);
    TRY(item_shape, builder->value.GetShape(item));
    ox_shape checked;
    CHECK_STATUS(ExportShape(item_shape, &checked));
    results.push_back(std::make_unique<Op>(Op{builder, item}));
  }
  for (int i = 0; i < count; ++i) out[i] = results[i].release();
  return absl::OkStatus();
}

// The CUDA plugin reads the packed projection and writes its gradient
// in [batch, time, 3, heads, depth] order. Attention drops the third axis.
int CudnnAttention(int64_t window, double rate, int backward, void* const* operands,
                   int count, void** out) {
  return Guard([&]() -> absl::Status {
    const bool dropout = rate != 0;
    if (!(rate >= 0 && static_cast<float>(rate) < 1) ||
        dropout != (static_cast<float>(rate) > 0))
      return Invalid("Attention dropout rate must be in [0, 1) in float32");
    if (count != (backward ? 4 : 1) + dropout)
      return Invalid("Unexpected attention operand count");
    const auto& b = static_cast<Op*>(operands[0])->builder;
    CHECK_STATUS(Active(b));
    std::vector<xla::XlaOp> inputs;
    std::vector<xla::Shape> layouts;
    for (int i = 0; i < count; ++i) {
      const auto& op = *static_cast<Op*>(operands[i]);
      if (op.builder != b) return Invalid("Attention operands belong to different builders");
      TRY(shape, b->value.GetShape(op.value));
      inputs.push_back(op.value);
      layouts.push_back(xla::ShapeUtil::MakeShape(shape.element_type(), shape.dimensions()));
    }
    const auto qkv = layouts[0];
    const auto type = qkv.element_type();
    if ((type != xla::BF16 && type != xla::F16) || qkv.dimensions().size() != 5 ||
        xla::ShapeUtil::IsZeroElementArray(qkv) || qkv.dimensions(2) != 3 ||
        qkv.dimensions(4) % 8 != 0)
      return Invalid("Attention expects nonempty BF16 or F16 [batch, time, 3, heads, depth] "
                     "with depth divisible by 8");
    const int64_t batch = qkv.dimensions(0), time = qkv.dimensions(1);
    const int64_t heads = qkv.dimensions(3), depth = qkv.dimensions(4);
    TRY(stats, xla::ShapeUtil::MakeValidatedShape(xla::F32, {batch, heads, time}));
    if (backward) {
      if (time == 1)
        return Invalid("cuDNN attention backward requires at least two time steps. "
                       "Use unfused attention for a single time step.");
      const auto output = xla::ShapeUtil::MakeShape(type, {batch, time, heads, depth});
      if (!xla::ShapeUtil::Compatible(layouts[1], stats) ||
          !xla::ShapeUtil::Compatible(layouts[2], output) ||
          !xla::ShapeUtil::Compatible(layouts[3], output))
        return Invalid("Incompatible attention operand shape or type");
    }
    if (dropout) {
      if (!xla::ShapeUtil::IsScalarWithElementType(layouts.back(), xla::S64))
        return Invalid("Attention expects a scalar S64 dropout seed");
      // Each invocation receives an independent seed. Restart its stream
      // at zero in both directions, including when replayed in a checkpoint.
      inputs.push_back(xla::ConstantR0<int64_t>(&b->value, 0));
      layouts.push_back(xla::ShapeUtil::MakeScalarShape(xla::S64));
    }

    xla::gpu::GpuBackendConfig backend;
    auto* config = backend.mutable_cudnn_fmha_backend_config();
    config->set_is_flash_attention(true);
    config->set_fmha_scale(1.0 / std::sqrt(static_cast<double>(depth)));
    config->set_mask_type(xla::gpu::CudnnfMHABackendConfig::CAUSAL);
    config->set_max_seg_per_batch(1);
    // Canonicalize an unrestricted window before narrowing to XLA's int32 field.
    if (window >= time) window = 0;
    if (window < 0 || window > INT32_MAX) return Invalid("Invalid attention window");
    config->set_sliding_window_length(static_cast<int32_t>(window));
    config->set_dropout_rate(rate);
    std::string json;
    CHECK_STATUS(tsl::protobuf::util::MessageToJsonString(backend, &json));
    // The logical output is [B,H,T,D]. Its dense layout already stores
    // tokens in [B,T,H,D] order, so transposing back is a bitcast.
    const auto result = xla::ShapeUtil::MakeShapeWithDenseLayout(
        type, {batch, heads, time, depth}, {3, 1, 2, 0});
    const auto workspace = xla::ShapeUtil::MakeShape(xla::U8, {0});
    auto shape = backward
        ? xla::ShapeUtil::MakeTupleShape({qkv, workspace})
        : xla::ShapeUtil::MakeTupleShape({result, stats, workspace});
    auto name = backward ? "__cudnn$fmhaPackedSoftmaxBackward" : "__cudnn$fmhaPackedSoftmax";
    auto call = xla::CustomCallWithLayout(&b->value, name, inputs, shape, layouts, json);
    auto output = xla::GetTupleElement(call, 0);
    if (backward) return SaveOp(b, output, out);
    return Unpack(b, xla::Tuple(&b->value, {xla::Transpose(output, {0, 2, 1, 3}),
                                           xla::GetTupleElement(call, 1)}), 2, out);
  });
}

// Derive offsets here. A start mask can never address outside a projection,
// even if more documents arrive than the caller reserved space for.
absl::StatusOr<DocumentLayout> Documents(const Op& mask, int64_t slots) {
  const auto& b = mask.builder;
  TRY(mask_shape, b->value.GetShape(mask.value));
  if (mask_shape.element_type() != xla::PRED || mask_shape.dimensions().size() != 2 ||
      xla::ShapeUtil::IsZeroElementArray(mask_shape))
    return Invalid("Segment starts must be a nonempty Pred [batch, time]");
  const int64_t batch = mask_shape.dimensions(0), time = mask_shape.dimensions(1);
  if (slots < 2 || slots > time || batch > INT32_MAX / 2 / time)
    return Invalid("Use between two and time slots per row and at most INT32_MAX/2 tokens");
  const int64_t n = batch * time, capacity = batch * slots;
  // Forward, backward and the capacity check share one layout per start mask.
  // XlaOp handles are local to this builder and never retain it.
  for (const auto& layout : b->documents)
    if (layout.capacity == capacity && layout.starts.IsIdenticalTo(mask.value))
      return layout;

  // Reserve one start per row, then take the earliest remaining starts.
  // Restoring token order after truncation makes overflow prefix-stable.
  auto* builder = &b->value;
  auto scalar = [&](int64_t x) { return xla::ConstantR0<int32_t>(builder, x); };
  auto slice = [](xla::XlaOp x, int64_t lo, int64_t hi) {
    return xla::Slice(x, {lo}, {hi}, {1});
  };
  xla::XlaBuilder compare("ascending_segment_position");
  const auto key_type = xla::ShapeUtil::MakeShape(xla::S32, {});
  auto lhs = xla::Parameter(&compare, 0, key_type, "lhs");
  auto rhs = xla::Parameter(&compare, 1, key_type, "rhs");
  TRY(less, compare.Build(xla::Lt(lhs, rhs)));
  auto sorted = [&](xla::XlaOp x) {
    return xla::Sort({x}, less, 0, /*is_stable=*/false);
  };
  const auto i = xla::Iota(builder, xla::S32, n);
  auto starts = xla::Select(xla::Reshape(mask.value, {n}), i, xla::Broadcast(scalar(n), {n}));
  auto priority = xla::Select(xla::Eq(xla::Rem(i, scalar(time)), scalar(0)),
                              xla::Sub(i, scalar(n)), starts);
  auto ordered = sorted(priority);
  auto prefix = slice(ordered, 0, capacity);
  auto positions = sorted(xla::Select(xla::Lt(prefix, scalar(0)),
                                       xla::Add(prefix, scalar(n)), prefix));
  auto boundaries = xla::ConcatInDim(builder, {positions, xla::Broadcast(scalar(n), {1})}, 0);
  auto lengths = xla::Sub(slice(boundaries, 1, capacity + 1), positions);
  auto overflow = capacity == n
      ? xla::ConstantR0<bool>(builder, false)
      : xla::Lt(xla::Reshape(slice(ordered, capacity, capacity + 1), {}), scalar(n));
  b->documents.push_back({mask.value, batch, time, capacity, lengths, boundaries, overflow});
  return b->documents.back();
}

// Separate projections in [batch,time,heads,depth] order. cuDNN groups
// consecutive query heads that share one key/value head.
int SeparateAttention(int64_t window, int64_t slots, void* const* operands,
                      int count, void** out) {
  return Guard([&]() -> absl::Status {
    const int projections = count - (slots != 0);
    if (projections != 3 && projections != 6 && !(count == 1 && slots != 0))
      return Invalid("Expected a segment mask or an attention input tuple");
    const bool backward = projections == 6;
    const auto& b = static_cast<Op*>(operands[0])->builder;
    CHECK_STATUS(Active(b));
    auto* builder = &b->value;
    std::optional<DocumentLayout> documents;
    if (slots != 0) {
      const auto& mask = *static_cast<Op*>(operands[count - 1]);
      if (mask.builder != b) return Invalid("Attention operands belong to different builders");
      TRY(d, Documents(mask, slots));
      if (count == 1)
        return Unpack(b, xla::Tuple(builder, {d.lengths, d.boundaries, d.overflow}), 3, out);
      documents = d;
    }
    std::vector<xla::XlaOp> inputs;
    std::vector<xla::Shape> layouts;
    for (int i = 0; i < projections; ++i) {
      const auto& op = *static_cast<Op*>(operands[i]);
      if (op.builder != b) return Invalid("Attention operands belong to different builders");
      TRY(shape, b->value.GetShape(op.value));
      inputs.push_back(op.value);
      layouts.push_back(xla::ShapeUtil::MakeShape(shape.element_type(), shape.dimensions()));
    }
    const auto& q = layouts[0];
    const auto& k = layouts[1];
    const auto type = q.element_type();
    if ((type != xla::BF16 && type != xla::F16) || k.element_type() != type ||
        q.dimensions().size() != 4 || k.dimensions().size() != 4 ||
        xla::ShapeUtil::IsZeroElementArray(q) || xla::ShapeUtil::IsZeroElementArray(k) ||
        !xla::ShapeUtil::Compatible(k, layouts[2]))
      return Invalid("Expected nonempty BF16 or F16 [batch, time, heads, depth] "
                     "with matching key and value shapes");
    const int64_t batch = q.dimensions(0), time = q.dimensions(1);
    const int64_t heads = q.dimensions(2), kv_heads = k.dimensions(2), depth = q.dimensions(3);
    if (batch != k.dimensions(0) || time != k.dimensions(1) || depth != k.dimensions(3) ||
        heads % kv_heads != 0)
      return Invalid("Query and key must agree on batch, time and depth, "
                     "with a multiple of the key heads");
    if (depth > 128 || depth % 8 != 0)
      return Invalid("Attention depth must be a multiple of 8 up to 128");
    if (window >= time) window = 0;
    if (window < 0 || window > INT32_MAX) return Invalid("Invalid attention window");
    // Keep one padded set of softmax statistics per document. Some cuDNN
    // backward graphs do not accept ragged statistics.
    const int64_t rows = documents ? documents->capacity : batch;
    TRY(stats, xla::ShapeUtil::MakeValidatedShape(xla::F32, {rows, heads, time}));
    if (backward) {
      if (time == 1)
        return Invalid("cuDNN attention backward requires at least two time steps. "
                       "Use unfused attention for a single time step.");
      if (!xla::ShapeUtil::Compatible(layouts[3], stats) ||
          !xla::ShapeUtil::Compatible(layouts[4], q) ||
          !xla::ShapeUtil::Compatible(layouts[5], q))
        return Invalid("Incompatible attention operand shape or type");
    }
    if (documents) {
      const auto& d = *documents;
      if (batch != d.batch || time != d.time)
        return Invalid("Segment starts and projections must agree on batch and time");
      if (heads > INT32_MAX / (batch * time) / depth)
        return Invalid("Segmented attention element offsets must fit in S32");
      // cuDNN takes element offsets, so Q/O and K/V need different strides.
      auto offset = [&](int64_t h) {
        return xla::Mul(d.boundaries, xla::ConstantR0<int32_t>(builder, h * depth));
      };
      inputs.insert(inputs.end(), {d.lengths, d.lengths, offset(heads), offset(kv_heads)});
      for (int i = 0; i < 4; ++i)
        layouts.push_back(xla::ShapeUtil::MakeShape(xla::S32, {d.capacity + (i >= 2)}));
    }
    xla::gpu::GpuBackendConfig backend;
    auto* config = backend.mutable_cudnn_fmha_backend_config();
    config->set_is_flash_attention(true);
    config->set_fmha_scale(1.0 / std::sqrt(static_cast<double>(depth)));
    using Mask = xla::gpu::CudnnfMHABackendConfig;
    config->set_mask_type(documents ? Mask::PADDING_CAUSAL : Mask::CAUSAL);
    config->set_max_seg_per_batch(documents ? slots : 1);
    config->set_sliding_window_length(window);
    TRY(scores, xla::ShapeUtil::MakeValidatedShape(type, {batch, heads, time, time}));
    *config->mutable_intermediate_tensor_shape() = scores.ToProto();
    // Tensors are BTHD, softmax probabilities are BHTT.
    auto dot = [](xla::DotDimensionNumbers* dims, int lhs_head, int lhs_contract,
                  int rhs_contract) {
      dims->add_lhs_batch_dimensions(0);
      dims->add_lhs_batch_dimensions(lhs_head);
      dims->add_rhs_batch_dimensions(0);
      dims->add_rhs_batch_dimensions(2);
      dims->add_lhs_contracting_dimensions(lhs_contract);
      dims->add_rhs_contracting_dimensions(rhs_contract);
    };
    if (backward) {
      dot(config->mutable_bmm1_grad_gemm1_dot_dimension_numbers(), 1, 2, 1);
      dot(config->mutable_bmm1_grad_gemm2_dot_dimension_numbers(), 1, 3, 1);
      dot(config->mutable_bmm2_grad_gemm1_dot_dimension_numbers(), 1, 2, 1);
      dot(config->mutable_bmm2_grad_gemm2_dot_dimension_numbers(), 2, 3, 3);
    } else {
      dot(config->mutable_bmm1_dot_dimension_numbers(), 2, 3, 3);
      dot(config->mutable_bmm2_dot_dimension_numbers(), 1, 3, 1);
    }
    std::string json;
    CHECK_STATUS(tsl::protobuf::util::MessageToJsonString(backend, &json));
    auto result = [&](int64_t h) {
      return xla::ShapeUtil::MakeShapeWithDenseLayout(
          type, {batch, h, time, depth}, {3, 1, 2, 0});
    };
    const auto workspace = xla::ShapeUtil::MakeShape(xla::U8, {0});
    const auto shape = backward
        ? xla::ShapeUtil::MakeTupleShape({result(heads), result(kv_heads), result(kv_heads),
                                          workspace})
        : xla::ShapeUtil::MakeTupleShape({result(heads), stats, workspace});
    auto name = backward ? "__cudnn$fmhaSoftmaxBackward" : "__cudnn$fmhaSoftmax";
    auto call = xla::CustomCallWithLayout(builder, name, inputs, shape, layouts, json);
    auto tensor = [&](int index) {
      auto y = xla::Transpose(xla::GetTupleElement(call, index), {0, 2, 1, 3});
      // Don't expose activations or gradients spanning a truncated boundary.
      return documents ? xla::Select(documents->overflow, xla::ZerosLike(y), y) : y;
    };
    if (backward)
      return Unpack(b, xla::Tuple(builder, {tensor(0), tensor(1), tensor(2)}), 3, out);
    return Unpack(b, xla::Tuple(builder, {tensor(0), xla::GetTupleElement(call, 1)}), 2, out);
  });
}

int TritonCall(const char* config, void* const* operands, int count,
               const ox_shape* results, int result_count,
               const ox_alias* aliases, int alias_count, void** out) {
  return Guard([&]() -> absl::Status {
    if (count < 1 || result_count < 1)
      return Invalid("Triton kernels need inputs and outputs");
    const auto& b = static_cast<Op*>(operands[0])->builder;
    CHECK_STATUS(Active(b));
    std::vector<xla::XlaOp> values;
    std::vector<xla::Shape> in_shapes;
    std::vector<xla::Shape> out_shapes;
    values.reserve(count);
    in_shapes.reserve(count);
    out_shapes.reserve(result_count);
    for (int i = 0; i < count; ++i) {
      const auto& op = *static_cast<Op*>(operands[i]);
      if (op.builder != b) return Invalid("Triton operands belong to different builders");
      values.push_back(op.value);
      TRY(shape, b->value.GetShape(op.value));
      // The kernel sees dense, row-major inputs regardless of operand layout.
      in_shapes.push_back(xla::ShapeUtil::MakeShape(shape.element_type(), shape.dimensions()));
    }
    for (int i = 0; i < result_count; ++i) {
      TRY(shape, Shape(results[i]));
      out_shapes.push_back(std::move(shape));
    }
    auto result = xla::ShapeUtil::MakeTupleShape(out_shapes);
    std::vector<std::pair<xla::ShapeIndex, std::pair<int64_t, xla::ShapeIndex>>> mapping;
    std::optional<xla::XlaScopedFrontendAttributesAssignment> scope;
    if (alias_count) {
      CHECK_STATUS(CheckAliases(in_shapes, result, aliases, alias_count));
      std::string mutable_inputs;
      for (int i = 0; i < alias_count; ++i) {
        const auto [p, o] = aliases[i];
        mapping.push_back({{o}, {p, {}}});
        if (i) mutable_inputs += ',';
        mutable_inputs += std::to_string(p);
      }
      // xla::frontend::kXlaNoInvariantOperands marks the whole slice mutable,
      // including repeated operands. The GPU emitter could otherwise mark
      // identical slices noalias.
      xla::FrontendAttributes attributes;
      (*attributes.mutable_map())["xla.no_invariant_operands"] = mutable_inputs;
      scope.emplace(&b->value, std::move(attributes));
    }
    auto call = xla::CustomCallWithLayout(
        &b->value, "__gpu$xla.gpu.triton", values, result, in_shapes, config,
        /*has_side_effect=*/false, mapping);
    // These operand numbers belong only to the call, never to the tuple
    // projections that Unpack adds to the same builder.
    scope.reset();
    return Unpack(b, call, result_count, out);
  });
}

int OptimizationBarrierMany(void* const* operands, int count, void** out) {
  return Guard([&]() -> absl::Status {
    if (count < 1) return Invalid("An optimization barrier needs at least one operand");
    const auto& b = static_cast<Op*>(operands[0])->builder;
    CHECK_STATUS(Active(b));
    std::vector<xla::XlaOp> values;
    values.reserve(count);
    for (int i = 0; i < count; ++i) {
      const auto& op = *static_cast<Op*>(operands[i]);
      if (op.builder != b) return Invalid("Barrier operands belong to different builders");
      values.push_back(op.value);
    }
    auto tuple = xla::Tuple(&b->value, values);
    return Unpack(b, xla::OptimizationBarrier(tuple), count, out);
  });
}

int WhileLoop(void* condition, const ox_branch* body, void** out) {
  return Guard([&]() -> absl::Status {
    if (body->count < 1) return Invalid("A loop needs at least one initial value");
    const auto& b = static_cast<Op*>(body->operands[0])->builder;
    CHECK_STATUS(Active(b));
    ox_branch cond{condition, body->operands, body->count};
    TRY(test, Wrap(b, "condition", cond));
    if (!xla::ShapeUtil::IsScalarWithElementType(test.output, xla::PRED))
      return Invalid("While condition must return one scalar predicate");
    TRY(step, Wrap(b, "body", *body));
    if (!xla::ShapeUtil::Compatible(step.input, step.output))
      return Invalid("While body must return a tuple matching the initial values");
    auto init = xla::Tuple(&b->value, step.operands);
    return Unpack(b, xla::While(test.callee, step.callee, init), body->count, out);
  });
}

int TupleSize(void* computation, int* out) {
  return Guard([&]() -> absl::Status {
    TRY(shape, static_cast<Computation*>(computation)->value.GetProgramShape());
    if (!shape.result().IsTuple()) return Invalid("Expected tuple outputs from a branch");
    *out = shape.result().tuple_shapes_size();
    return absl::OkStatus();
  });
}

int Conditional(void* predicate, const ox_branch* on_true, const ox_branch* on_false,
                int count, void** out) {
  return Guard([&]() -> absl::Status {
    auto& p = *static_cast<Op*>(predicate);
    const auto& b = p.builder;
    CHECK_STATUS(Active(b));
    TRY(shape, b->value.GetShape(p.value));
    if (!xla::ShapeUtil::IsScalarWithElementType(shape, xla::PRED))
      return Invalid("Conditional needs a scalar predicate");
    TRY(yes, Wrap(b, "on_true", *on_true));
    TRY(no, Wrap(b, "on_false", *on_false));
    if (!yes.output.IsTuple() || yes.output.tuple_shapes_size() != count ||
        !xla::ShapeUtil::Compatible(yes.output, no.output))
      return Invalid("Conditional branches must return matching tuples");
    auto lhs = xla::Tuple(&b->value, yes.operands);
    auto rhs = xla::Tuple(&b->value, no.operands);
    return Unpack(b, xla::Conditional(p.value, lhs, yes.callee, rhs, no.callee), count, out);
  });
}

int HloText(void* computation, const char** out) {
  return Guard([&]() -> absl::Status {
    auto* c = static_cast<Computation*>(computation);
    std::lock_guard<std::mutex> lock(c->mutex);
    if (c->hlo.empty()) {
      const auto& proto = c->value.proto();
      TRY(config, xla::HloModule::CreateModuleConfigFromProto(proto, xla::DebugOptions()));
      TRY(module, xla::HloModule::CreateFromProto(proto, config));
      c->hlo = module->ToString();
    }
    *out = c->hlo.c_str();
    return absl::OkStatus();
  });
}
void LegalizeDeprecatedStablehlo(mlir::ModuleOp module) {
  std::vector<mlir::stablehlo::DotOp> dots;
  module.walk([&](mlir::stablehlo::DotOp op) { dots.push_back(op); });
  for (auto op : dots) {
    auto lhs_type = mlir::dyn_cast<mlir::RankedTensorType>(op.getLhs().getType());
    if (!lhs_type || lhs_type.getRank() == 0) continue;
    mlir::OpBuilder builder(op);
    auto dims = mlir::stablehlo::DotDimensionNumbersAttr::get(
        op.getContext(),
        /*lhsBatchingDimensions=*/{},
        /*rhsBatchingDimensions=*/{},
        /*lhsContractingDimensions=*/{lhs_type.getRank() - 1},
        /*rhsContractingDimensions=*/{0});
    auto replacement = mlir::stablehlo::DotGeneralOp::create(
        builder, op.getLoc(), op.getType(), op.getLhs(), op.getRhs(), dims,
        op.getPrecisionConfigAttr(), mlir::stablehlo::DotAlgorithmAttr());
    op.replaceAllUsesWith(replacement.getResult());
    op.erase();
  }
}

int Compile(void* client, void* computation, int replicated, void** out) {
  return Guard([&]() -> absl::Status {
    const auto& c = *static_cast<Client*>(client);
    TRY(submission, c->Begin());
    const auto* program = static_cast<Computation*>(computation);
    TRY(shape, program->value.GetProgramShape());
    xla::CompileOptions options;
    // Preserve explicit rounding when a value is widened again. With excess
    // precision XLA can replace f32 -> bf16 -> f32 by the original f32.
    if (!c->use_stablehlo) {
      options.env_option_overrides.emplace_back("xla_allow_excess_precision", false);
    }
    // cuDNN handles only some ragged products. In particular the weight
    // gradient would expand to a dense [groups, rows, width] intermediate
    // on our CUDA toolchain. Allow Triton for these programs alone.
    if (program->uses_ragged_dot) {
      auto platform = c->value->platform_name();
      if (platform != "cuda" && platform != "CUDA")
        return Invalid("Ragged dot requires CUDA");
      for (auto* device : c->value->devices()) {
        const auto* cc = CudaCapability(device);
        int major = 0;
        if (!cc || std::sscanf(cc->c_str(), "%d", &major) != 1 || major < 8)
          return Invalid("Ragged dot requires compute capability 8.0 or newer");
      }
      options.env_option_overrides.emplace_back("xla_gpu_experimental_triton_ragged_dot", true);
    }
    const int local = replicated ? c->value->addressable_device_count() : 1;
    const int total = replicated ? c->value->device_count() : 1;
    if (program->required_replicas && program->required_replicas != total)
      return Invalid("The computation requires a different number of replicas");
    if (replicated) {
      int64_t base = static_cast<int64_t>(c->value->process_index()) * local;
      if (local <= 0 || total % local != 0 || base < 0 || base + local > total)
        return Invalid("Replication requires equal numbers of devices per process");
      TRY(assignment, c->value->GetDefaultDeviceAssignment(total, 1));
      for (int i = 0; i < local; ++i) {
        auto* device = c->value->addressable_devices()[i];
        if (assignment(base + i, 0) != device->global_device_id().value())
          return Invalid("PJRT replica assignment is not in process and local device order");
      }
      options.executable_build_options.set_num_replicas(total);
      options.executable_build_options.set_device_assignment(assignment);
    }
    std::unique_ptr<xla::PjRtLoadedExecutable> executable;
    if (c->use_stablehlo) {
      auto ctx = std::make_unique<mlir::MLIRContext>();
      TRY(module, xla::ConvertHloToStablehlo(*ctx, &program->value.proto()));
      LegalizeDeprecatedStablehlo(*module);
      xla::MaybeOwningMlirModule mlir_module(std::move(ctx), std::move(module));
      TRY(loaded, c->value->CompileAndLoad(std::move(mlir_module), options));
      executable = std::move(loaded);
    } else {
      TRY(loaded, c->value->CompileAndLoad(program->value, options));
      executable = std::move(loaded);
    }
    auto devices = executable->addressable_devices();
    if (devices.size() != static_cast<size_t>(local) ||
        !std::equal(devices.begin(), devices.end(), c->value->addressable_devices().begin()))
      return Invalid("Executable does not match the requested local devices");
    *out = new Executable{c, std::move(executable), std::move(shape), program->aliases};
    return absl::OkStatus();
  });
}
int ExecutableCounts(void* executable, int* devices, int* inputs, int* outputs) {
  return Guard([&]() -> absl::Status {
    auto* e = static_cast<Executable*>(executable);
    *devices = e->value->addressable_devices().size();
    *inputs = e->shape.parameters_size();
    *outputs = OutputCount(e);
    return absl::OkStatus();
  });
}
int ExecutableOutputShape(void* executable, int index, ox_shape* out) {
  return Guard([&]() -> absl::Status {
    auto* e = static_cast<Executable*>(executable);
    if (index < 0 || index >= OutputCount(e)) return Invalid("Output index out of range");
    const auto& result = e->shape.result();
    return ExportShape(result.IsTuple() ? result.tuple_shapes(index) : result, out);
  });
}
int Execute(void* executable, const ox_argument* arguments, int replicas,
            int count, int asynchronous, void** outputs) {
  return Guard([&]() -> absl::Status {
    auto* e = static_cast<Executable*>(executable);
    TRY(submission, e->client->Begin());
    if (count != e->shape.parameters_size()) return Invalid("Incorrect number of executable arguments");
    auto devices = e->value->addressable_devices();
    if (devices.size() != static_cast<size_t>(replicas))
      return Invalid("Incorrect number of local replicas");
    size_t input_count = devices.size() * count;
    std::vector<std::vector<xla::PjRtBuffer*>> inputs(devices.size());
    std::vector<Buffer> borrowed;
    borrowed.reserve(input_count);
    xla::ExecuteOptions options;
    if (asynchronous)
      options.execution_mode = xla::ExecuteOptions::ExecutionMode::kAsynchronous;
    options.strict_shape_checking = true;
    options.non_donatable_input_indices.reserve(count);
    for (int p = 0; p < count; ++p) options.non_donatable_input_indices.insert(p);
    for (size_t r = 0; r < devices.size(); ++r) {
      inputs[r].reserve(count);
      for (int p = 0; p < count; ++p) {
        TRY(buffer, Borrow(arguments[r * count + p].buffer));
        if (buffer->client != e->client) return Invalid("Buffer belongs to a different client");
        const auto& expected = e->shape.parameters(p);
        if (buffer->value->element_type() != expected.element_type() ||
            buffer->value->dimensions() != expected.dimensions())
          return Invalid("Argument element type or dimensions do not match the computation");
        if (buffer->value->device() != devices[r])
          return Invalid("Buffer is on a different device from the executable");
        inputs[r].push_back(buffer->value.get());
        borrowed.push_back(std::move(buffer));
      }
    }
    // Keep a reference for every position, including repeated inputs. Retire
    // the caller's slots before testing exclusivity. PJRT shares one set of
    // non-donatable indices across the local replicas, so protect the entire
    // column if any replica borrows its input or has another live owner.
    for (size_t i = 0; i < input_count; ++i) {
      if (arguments[i].donate) BufferRelease(arguments[i].buffer);
    }
    for (const auto& alias : e->aliases) {
      int p = alias.parameter;
      bool exclusive = true;
      for (size_t i = p; i < input_count; i += count) {
        if (!arguments[i].donate || borrowed[i]->references.load() != 1) {
          exclusive = false;
          break;
        }
      }
      if (exclusive) options.non_donatable_input_indices.erase(p);
    }
    // Execute supplies one completion event per device. PJRT tracks input
    // buffer dependencies, but buffer readiness alone need not convey all
    // execution errors. Join earlier dispatches without waiting on the host.
    std::optional<std::vector<xla::Future<>>> completed(std::in_place);
    TRY(results, e->value->Execute(inputs, options, completed));
    DispatchGuard pending{completed};
    if (results.size() != devices.size() || !completed || completed->size() != devices.size())
      return absl::InternalError("Unexpected number of execution replicas");
    for (const auto& done : *completed) {
      if (!done.IsValid())
        return absl::InternalError("Missing execution completion event");
      if (asynchronous) e->client->Track(done);
    }
    if (asynchronous) pending.armed = false;
    const xla::Future<>* previous = nullptr;
    for (const auto& input : borrowed) {
      const auto* done = input->completion.get();
      if (done && done != previous) {
        completed->push_back(*done);
        previous = done;
      }
    }
    std::shared_ptr<const xla::Future<>> completion;
    if (asynchronous) {
      completion = std::make_shared<xla::Future<>>(xla::JoinFutures(*completed));
    } else {
      auto status = xla::JoinFutures(*completed).Await();
      pending.armed = false;
      if (!status.ok()) return status;
    }
    std::vector<std::unique_ptr<BufferSlot>> owned;
    const size_t output_count = OutputCount(e);
    owned.reserve(devices.size() * output_count);
    for (size_t r = 0; r < devices.size(); ++r) {
      if (results[r].size() != output_count)
        return absl::InternalError("Unexpected number of execution results");
      for (auto& result : results[r]) {
        if (!result || result->device() != devices[r])
          return absl::InternalError("Result on unexpected device");
        owned.push_back(std::make_unique<BufferSlot>(
            Buffer(new Storage(e->client, std::move(result)))));
        owned.back()->buffer->completion = completion;
      }
      for (const auto& [p, o] : e->aliases) {
        if (!options.non_donatable_input_indices.contains(p) && inputs[r][p]->IsDeleted())
          owned[r * output_count + o]->buffer->donated_parameter = p;
      }
    }
    for (size_t i = 0; i < owned.size(); ++i) outputs[i] = owned[i].release();
    return absl::OkStatus();
  });
}

const ox_api api = {
    sizeof(ox_api), Error, Destroy, ClientCreate, GpuCreate, PluginCreate, ClientShutdown, ClientInfo,
    ClientCudaCapability, ClientDeviceCount, ClientProcessIndex,
    ClientBytesInUse, BufferCreate, BufferRetain, BufferRelease, BufferReferenceCount,
    BufferDonatedParameter, BufferDevice, BufferShape, BufferAwaitReady, BufferCopy, BuilderCreate,
    Parameter, Constant, Binary, Dot, Unary, OptimizationBarrierMany, Select, Slice,
    ReplicaId, Collective, CollectivePermute, Iota, Argsort, Gather,
    IndexAdd, Concatenate, Reshape, Transpose,
    Broadcast, Reduce, Convert, Bitcast, OpShape,
    ComputationBuild, HloText, Compile, ExecutableCounts, ExecutableOutputShape, Execute,
    WhileLoop, TupleSize, Conditional, DynamicUpdateSlice, CudnnAttention, TritonCall,
    Nvfp4Dot<false>, RaggedDot, Nvfp4Dot<true>, SeparateAttention};
}  // namespace

extern "C" const ox_api* ocaml_openxla_get_api(int version) {
  return version == OX_ABI_VERSION ? &api : nullptr;
}
