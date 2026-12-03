// NVQIR backend for cuqml's CUDA-Q simulation targets, `cuqml` and `cuqml-tensornet`.
//
// This file holds no amplitudes. It buffers gates and forwards them to
// cuqml._bridge, which owns the state vector on the GPU for the whole
// circuit -- or, for the tensor network, the circuit's gates. See that module for
// why the split is this way round.
//
// Build (there is no cmake or nvcc on this image, and none is needed -- this
// translation unit is pure C++; every kernel lives on the Python side):
//
//   g++ -std=c++20 -fPIC -shared -O2 \
//       -I$CUDA_QUANTUM_PATH/include -I/usr/include/python3.12 \
//       -DCUQML_SIMULATOR_NAME=cuqml_sv_fp32 \
//       -DCUQML_METHOD='"sv"' -DCUQML_PRECISION='"fp32"' \
//       nvqir_cuqml.cpp -o libnvqir-cuqml_sv_fp32.so \
//       -L$CUDA_QUANTUM_PATH/lib -lnvqir -lcudaq-common -lpython3.12
//
// nvqir.py, beside this file, does exactly this, at the first `import cuqml`.

#include "nvqir/CircuitSimulator.h"

#include <Python.h>

#include <complex>
#include <cstdarg>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

// The two axes the target files offer -- the method, a target of its own, and the
// precision, its option -- fixed at compile time because NVQIR selects a plugin
// rather than switching inside one. CUQML_SIMULATOR_NAME is what CUDA-Q registers and
// loads; the other two are handed to the bridge, which allocates the state for that
// method at that precision and refuses any other by name.
//
// Each build is one method at one precision end to end: the angles and matrices
// CUDA-Q hands over, and the amplitudes the state vector publishes, are all `Scalar`,
// fixed by CUQML_PRECISION when it is built. fp32 and fp64 are two builds, as the
// nvidia target's are, and the tensor network's two more, from this same source.
#ifndef CUQML_SIMULATOR_NAME
#define CUQML_SIMULATOR_NAME cuqml_sv_fp32
#endif
#ifndef CUQML_METHOD
#define CUQML_METHOD "sv"
#endif
#ifndef CUQML_PRECISION
#define CUQML_PRECISION "fp32"
#endif

namespace {

constexpr bool kFp64 = std::string_view(CUQML_PRECISION) == "fp64";
static_assert(kFp64 || std::string_view(CUQML_PRECISION) == "fp32",
              "CUQML_PRECISION must be \"fp32\" or \"fp64\"");
/// The state's scalar type, and the one CUDA-Q hands gate angles and matrices over in.
using Scalar = std::conditional_t<kFp64, double, float>;

constexpr bool kNetwork = std::string_view(CUQML_METHOD) == "tn";
static_assert(kNetwork || std::string_view(CUQML_METHOD) == "sv",
              "CUQML_METHOD must be \"sv\" or \"tn\"");

/// RAII for the GIL, plus first-use interpreter startup.
///
/// When CUDA-Q is driven from Python -- the normal case -- the interpreter is already
/// running and we must borrow it: Py_Initialize() there would corrupt it. The other
/// branch is for an nvq++-compiled binary, where no interpreter exists yet.
class PythonCall {
  PyGILState_STATE gil;

public:
  PythonCall() {
    if (!Py_IsInitialized()) {
      Py_Initialize();
      // Released below; without this the GIL is held for the process lifetime and
      // any other thread that touches Python deadlocks.
      PyEval_SaveThread();
    }
    gil = PyGILState_Ensure();
  }
  ~PythonCall() { PyGILState_Release(gil); }

  PythonCall(const PythonCall &) = delete;
  PythonCall &operator=(const PythonCall &) = delete;
};

/// The seed last handed to the bridge, by any of this build's simulators -- CUDA-Q 0.16
/// keeps one on each of its threads, and the bridge's generator is one for the process.
/// See setRandomSeed.
std::mutex seedMutex;
std::optional<std::size_t> forwardedSeed;

/// Take the pending Python exception and render it as text.
///
/// Without this the caller sees "a bridge call raised" and has to go hunting in a
/// traceback for the reason -- which matters most for the errors this backend raises
/// deliberately, such as an unsupported gate, where the message *is* the diagnosis.
/// The traceback is still printed for context.
std::string fetchPythonError() {
  if (!PyErr_Occurred())
    return "no Python exception set";

  PyObject *type = nullptr, *value = nullptr, *traceback = nullptr;
  PyErr_Fetch(&type, &value, &traceback);
  PyErr_NormalizeException(&type, &value, &traceback);

  std::string message = "could not render the Python exception";
  if (value) {
    if (PyObject *str = PyObject_Str(value)) {
      if (const char *utf8 = PyUnicode_AsUTF8(str))
        message = utf8;
      Py_DECREF(str);
    }
  }

  // Restore and print so the traceback still reaches the user, then clear.
  PyErr_Restore(type, value, traceback);
  PyErr_Print();
  return message;
}

/// Borrow a contiguous buffer from a Python object (a numpy array here) without
/// touching a single element through the Python API.
///
/// This is why the bridge returns numpy arrays rather than lists. A list crossing
/// costs one PyObject per element -- per amplitude, or per shot -- which at 28 qubits
/// is 268 million objects for a state that is only 2 GB of actual data. With the
/// buffer protocol the same transfer is one memcpy.
class BorrowedBuffer {
  Py_buffer view{};
  bool acquired = false;

public:
  explicit BorrowedBuffer(PyObject *obj, const char *what) {
    if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) != 0) {
      PyErr_Clear();
      throw std::runtime_error(std::string("cuqml target: ") + what +
                               " did not expose a contiguous buffer");
    }
    acquired = true;
  }
  ~BorrowedBuffer() {
    if (acquired)
      PyBuffer_Release(&view);
  }

  BorrowedBuffer(const BorrowedBuffer &) = delete;
  BorrowedBuffer &operator=(const BorrowedBuffer &) = delete;

  const void *data() const { return view.buf; }
  Py_ssize_t bytes() const { return view.len; }

  template <typename T>
  const T *as() const {
    return static_cast<const T *>(view.buf);
  }
  template <typename T>
  std::size_t count() const {
    return static_cast<std::size_t>(view.len) / sizeof(T);
  }
};

/// Import cuqml._bridge once and keep the reference.
PyObject *bridgeModule() {
  static PyObject *mod = nullptr;
  if (mod)
    return mod;
  mod = PyImport_ImportModule("cuqml._bridge");
  if (!mod) {
    PyErr_Print();
    throw std::runtime_error(
        "cuqml target: could not import cuqml._bridge. Is cuqml "
        "installed in the interpreter running CUDA-Q?");
  }
  return mod;
}

/// Call a bridge function, converting a Python exception into a C++ one so that
/// CUDA-Q reports it rather than dying inside the interpreter.
PyObject *callBridge(const char *fn, const char *fmt = nullptr, ...) {
  PyObject *mod = bridgeModule();
  PyObject *result = nullptr;

  if (!fmt) {
    result = PyObject_CallMethod(mod, fn, nullptr);
  } else {
    va_list args;
    va_start(args, fmt);
    PyObject *callable = PyObject_GetAttrString(mod, fn);
    if (!callable) {
      va_end(args);
      PyErr_Print();
      throw std::runtime_error(std::string("cuqml target: no bridge function ") +
                               fn);
    }
    PyObject *argTuple = Py_VaBuildValue(fmt, args);
    va_end(args);
    if (!argTuple) {
      Py_DECREF(callable);
      PyErr_Print();
      throw std::runtime_error(
          std::string("cuqml target: could not build args for ") + fn);
    }
    result = PyObject_CallObject(callable, argTuple);
    Py_DECREF(argTuple);
    Py_DECREF(callable);
  }

  if (!result) {
    throw std::runtime_error(std::string("cuqml target: bridge call '") + fn +
                             "' raised: " + fetchPythonError());
  }
  return result;
}

/// The state handed to CUDA-Q for `cudaq.get_state()`.
///
/// Holds the bridge's numpy array alive and points straight into its buffer, so the
/// amplitudes are copied exactly once -- the device-to-host transfer that `get_state`
/// inherently asks for -- and never again. Copying into a std::vector would have
/// doubled that for no benefit; at 28 qubits it is 2 GB per copy.
///
/// `isDeviceData()` stays false, which is accurate: this really is host memory. The
/// live GPU state remains in the Python session's torch tensor, whose lifetime torch
/// controls, so publishing its device pointer would hand CUDA-Q a pointer that can be
/// freed underneath it.
class CuQMLSimulationState : public cudaq::SimulationState {
  PyObject *owner = nullptr;   // the numpy array backing `view`
  Py_buffer view{};
  bool hasView = false;
  std::size_t numQubits = 0;

  using Amp = std::complex<Scalar>;
  static constexpr precision kPrecision = kFp64 ? precision::fp64 : precision::fp32;

  const Amp *amps() const { return static_cast<const Amp *>(view.buf); }
  std::size_t size() const {
    return hasView ? (std::size_t)view.len / sizeof(Amp) : 0;
  }

public:
  /// Takes a NEW reference to `array`, which must expose a contiguous buffer of
  /// `Amp` -- complex64 at fp32, complex128 at fp64. The GIL must be held.
  CuQMLSimulationState(PyObject *array, std::size_t nQubits)
      : owner(array), numQubits(nQubits) {
    if (PyObject_GetBuffer(owner, &view, PyBUF_SIMPLE) != 0) {
      PyErr_Clear();
      Py_DECREF(owner);
      owner = nullptr;
      throw std::runtime_error(
          "cuqml target: state amplitudes did not expose a contiguous buffer");
    }
    hasView = true;
  }

  ~CuQMLSimulationState() override { destroyState(); }

  CuQMLSimulationState(const CuQMLSimulationState &) = delete;
  CuQMLSimulationState &operator=(const CuQMLSimulationState &) = delete;

  Tensor getTensor(std::size_t tensorIdx = 0) const override {
    if (tensorIdx != 0)
      throw std::runtime_error(
          "cuqml target: state is a single tensor; index " +
          std::to_string(tensorIdx) + " is out of range.");
    return Tensor{const_cast<void *>(static_cast<const void *>(amps())),
                  std::vector<std::size_t>{size()}, kPrecision};
  }

  std::vector<Tensor> getTensors() const override { return {getTensor(0)}; }
  std::size_t getNumTensors() const override { return 1; }
  std::size_t getNumQubits() const override { return numQubits; }
  precision getPrecision() const override { return kPrecision; }

  /// `|<this|other>|` -- the MODULUS of the inner product, which is the quantity
  /// CUDA-Q's state-vector backends return and what `SimulationState`'s contract asks
  /// for. Returning the signed complex value is a silent divergence: right type,
  /// plausible size, wrong quantity, and invisible unless the two states carry a
  /// relative phase (a self-overlap is real either way).
  ///
  /// It is the modulus of the RAW inner product, so there is deliberately no
  /// normalisation step: measured, `qpp-cpu` on `a = 2|0>, b = 3|0>` returns 6, not 1.
  /// Every state this backend produces is unitary-evolved from |0...0> and so already
  /// has norm 1, which is exactly why normalising here would never show up in a test
  /// while still being wrong.
  std::complex<double> overlap(const cudaq::SimulationState &other) override {
    if (other.getNumQubits() != numQubits)
      throw std::runtime_error(
          "cuqml target: cannot overlap states with different qubit counts.");
    auto otherTensor = other.getTensor(0);
    if (otherTensor.get_num_elements() != size())
      throw std::runtime_error(
          "cuqml target: cannot overlap states of different dimension.");

    const auto *a = amps();
    std::complex<double> sum{0., 0.};
    if (otherTensor.fp_precision == precision::fp32) {
      const auto *p = static_cast<std::complex<float> *>(otherTensor.data);
      for (std::size_t i = 0; i < size(); ++i)
        sum += std::conj(std::complex<double>(a[i].real(), a[i].imag())) *
               std::complex<double>(p[i].real(), p[i].imag());
    } else {
      const auto *p = static_cast<std::complex<double> *>(otherTensor.data);
      for (std::size_t i = 0; i < size(); ++i)
        sum += std::conj(std::complex<double>(a[i].real(), a[i].imag())) * p[i];
    }
    return {std::abs(sum), 0.0};
  }

  std::complex<double>
  getAmplitude(const std::vector<int> &basisState) override {
    if (basisState.size() != numQubits)
      throw std::runtime_error(
          "cuqml target: basis state has " + std::to_string(basisState.size()) +
          " bits but the state has " + std::to_string(numQubits) + " qubits.");
    // LSB ordering, matching NVQIR's default and the Python bridge.
    std::size_t idx = 0;
    for (std::size_t i = 0; i < basisState.size(); ++i)
      if (basisState[i])
        idx |= (1ULL << i);
    return {amps()[idx].real(), amps()[idx].imag()};
  }

  void dump(std::ostream &os) const override {
    const auto *a = amps();
    for (std::size_t i = 0; i < size(); ++i)
      os << "(" << a[i].real() << "," << a[i].imag() << ")\n";
  }

  void destroyState() override {
    if (!hasView && !owner)
      return;
    // A simulator can outlive the interpreter: NVQIR holds its simulator in a
    // function-local static, so this destructor can run during process teardown,
    // after Py_Finalize. Touching Python there makes PythonCall try to initialise an
    // already-finalised runtime, which aborts the process with
    // "_PyImport_Init: global import state already initialized". The buffer belonged
    // to the interpreter and died with it, so there is nothing left to release.
    if (!Py_IsInitialized()) {
      hasView = false;
      owner = nullptr;
      return;
    }
    // Releasing a buffer and dropping a reference are both Python operations.
    PythonCall gil;
    if (hasView) {
      PyBuffer_Release(&view);
      hasView = false;
    }
    Py_CLEAR(owner);
  }

  /// Building a simulation state from caller-supplied amplitudes belongs with
  /// state initialisation, which this backend does not support yet (see
  /// createStateFromData on the simulator). Refuse rather than hand back a state
  /// that silently ignores the data.
  std::unique_ptr<cudaq::SimulationState>
  createFromSizeAndPtr(std::size_t, void *, std::size_t) override {
    throw std::runtime_error(
        "cuqml target: constructing a state from user-provided amplitudes is not "
        "supported yet; initialise the qubits and apply gates instead.");
  }
};

class CuQMLCircuitSimulator : public nvqir::CircuitSimulatorBase<Scalar> {
  /// Gates buffered since the last time the state was actually needed. The base
  /// class has its own gateQueue and drains it through applyGate(); we append
  /// here instead of touching the state, so the Python side sees the whole
  /// circuit in one call and its fusing compiler has something to fuse.
  struct PendingGate {
    std::string name;
    std::vector<std::size_t> controls;
    std::vector<std::size_t> targets;
    std::vector<double> parameters;
    // The gate's matrix, which NVQIR attaches to every gate: a named gate's at this
    // call's angles, a custom operation's as registered, or its adjoint under `.adj`.
    // Dropping this is what made every custom unitary an unsupported gate.
    std::vector<std::complex<double>> matrix;
    // Whether this is a custom operation. `cudaq.register_operation` names a matrix
    // rather than a gate, and under any name, a built-in gate's own among them, so
    // neither the name nor the matrix says which a gate is: applyCustomOperation does.
    bool custom = false;
  };
  std::vector<PendingGate> pending;
  /// Whether the bridge's current session is this build's, begun and not since reset:
  /// only then does the bridge hold anything of this build's to deallocate.
  bool sessionStarted = false;
  /// The session this build last made current, held so its address cannot be reused by
  /// another: comparing it with the bridge's is then an identity check, not a call.
  PyObject *ownSession = nullptr;

  /// Make this build's session the bridge's current one. Every build -- each method,
  /// each precision -- drives the same Python module, so this runs before every use
  /// rather than once: after another build has run, the current session is that build's,
  /// and an fp32 build reading an fp64 session's amplitudes reads them as the wrong type.
  /// Checked by identity on every sync, so the bridge is called only when it differs.
  void ensureSession() {
    PyObject *current = PyObject_GetAttrString(bridgeModule(), "_SESSION");
    if (!current)
      throw std::runtime_error("cuqml target: the bridge has no _SESSION: " +
                               fetchPythonError());
    const bool mine = current == ownSession;
    Py_DECREF(current);
    if (!mine) {
      // Until begin returns, the current session is another build's, or there is none,
      // and a refusal from begin must not deallocate either.
      sessionStarted = false;
      PyObject *r = callBridge("begin", "(ss)", CUQML_METHOD, CUQML_PRECISION);
      Py_DECREF(r);
      PyObject *now = PyObject_GetAttrString(bridgeModule(), "_SESSION");
      if (!now)
        throw std::runtime_error("cuqml target: the bridge has no _SESSION: " +
                                 fetchPythonError());
      Py_XDECREF(ownSession);
      ownSession = now;
    }
    // On both paths: resetAfterFailure clears it, and a session left unmarked is never
    // deallocated, so the next kernel would start from the last one's state.
    sessionStarted = true;
  }

  /// Hand the buffered gates to Python. One call per real flush point.
  void syncToPython() {
    // Drain the *base class's* queue into `pending` first. There are two queues in
    // play: the base buffers GateApplicationTasks and only calls applyGate() when it
    // flushes, and applyGate() is what appends here. Any entry point that reads the
    // state must therefore flush the base queue too, or it acts on a stale state and
    // the outstanding gates land afterwards. That is not hypothetical: reset() came
    // in with `x` still sitting in the base queue, so the qubit was reset first and
    // then flipped -- a wrong answer with no error anywhere.
    flushGateQueue();

    PythonCall gil;

    // A failed sync must not corrupt the *next* kernel, whether the session was refused,
    // a gate raised or the state could not be allocated. CUDA-Q does not release a failed
    // kernel's qubits, so nQubitsAllocated keeps them. After a raised gate the next kernel
    // grew the state instead of starting fresh, and returned its (correct) result
    // tensored into a larger space -- right numbers, wrong dimension, no error. After a
    // state too large to allocate it asked for the failed qubits again on top of its own,
    // and so did every kernel after it, until the process restarted. Reset both sides
    // before rethrowing so a caught exception leaves a clean simulator.
    try {
      ensureSession();
      PyObject *r = callBridge("ensure_qubits", "(n)", (Py_ssize_t)nQubitsAllocated);
      Py_DECREF(r);

      if (pending.empty())
        return;

      PyObject *gateList = PyList_New(pending.size());
      for (std::size_t i = 0; i < pending.size(); ++i) {
        const auto &g = pending[i];

        PyObject *controls = PyList_New(g.controls.size());
        for (std::size_t j = 0; j < g.controls.size(); ++j)
          PyList_SET_ITEM(controls, j, PyLong_FromSize_t(g.controls[j]));

        PyObject *targets = PyList_New(g.targets.size());
        for (std::size_t j = 0; j < g.targets.size(); ++j)
          PyList_SET_ITEM(targets, j, PyLong_FromSize_t(g.targets[j]));

        PyObject *params = PyList_New(g.parameters.size());
        for (std::size_t j = 0; j < g.parameters.size(); ++j)
          PyList_SET_ITEM(params, j, PyFloat_FromDouble(g.parameters[j]));

        // Never empty: 4**k entries for a gate on k targets, a named gate's as much as a
        // custom operation's, so each gate costs that many complex numbers here. The
        // bridge builds a custom operation from it, and a named gate it has no builder
        // for; which of the two a gate is travels beside it rather than as a second
        // gate stream.
        PyObject *matrix = PyList_New(g.matrix.size());
        for (std::size_t j = 0; j < g.matrix.size(); ++j)
          PyList_SET_ITEM(matrix, j, PyComplex_FromDoubles(g.matrix[j].real(),
                                                           g.matrix[j].imag()));

        // "N" steals the reference, so the four lists are not leaked here; "O" takes
        // one of its own.
        PyObject *tup = Py_BuildValue("(sNNNNO)", g.name.c_str(), controls, targets,
                                      params, matrix, g.custom ? Py_True : Py_False);
        PyList_SET_ITEM(gateList, i, tup);
      }

      // Clear before the call, not after. The gates are already serialised into
      // gateList, and if the bridge raises -- an unsupported gate, say -- leaving them
      // buffered means the next flush replays the same failure, so every later
      // operation reports the *first* error instead of its own. That turns one
      // unsupported gate into a session that is stuck reporting a stale diagnosis.
      pending.clear();

      PyObject *flushed = callBridge("flush", "(N)", gateList);
      Py_DECREF(flushed);
    } catch (...) {
      resetAfterFailure();
      throw;
    }
  }

  /// A bridge call made after a sync, reset on failure as a failed sync is. The
  /// bridge refuses here too -- a tensor network that cannot measure, sample or return
  /// a state -- and a refusal that left CUDA-Q holding the failed kernel's qubits would
  /// hand them to the next kernel.
  template <typename Call> PyObject *resetOnFailure(Call &&call) {
    try {
      return call();
    } catch (...) {
      resetAfterFailure();
      throw;
    }
  }

  /// Return both sides to a pristine state after a failed sync.
  void resetAfterFailure() {
    pending.clear();
    try {
      if (sessionStarted) {
        PyObject *r = callBridge("deallocate");
        Py_DECREF(r);
      }
    } catch (...) {
      // Already unwinding; a secondary failure here must not mask the original.
    }
    sessionStarted = false;
    deallocateState(); // base: clears gateQueue, tracker, nQubitsAllocated
  }

protected:
  void applyGate(const GateApplicationTask &task) override {
    PendingGate g;
    g.name = task.operationName;
    g.controls = task.controls;
    g.targets = task.targets;
    g.parameters.reserve(task.parameters.size());
    for (auto p : task.parameters)
      g.parameters.push_back(static_cast<double>(p));
    // The base has already converted a multi-qubit custom matrix to LSB qubit ordering,
    // so it arrives in the convention the kernels index in and needs no reordering here.
    g.matrix.reserve(task.matrix.size());
    for (const auto &m : task.matrix)
      g.matrix.emplace_back(static_cast<double>(m.real()),
                            static_cast<double>(m.imag()));
    pending.push_back(std::move(g));
  }

  /// Allocation is recorded by the base class; the Python state is grown lazily at
  /// the next sync. Deferring is sound because appending a |0> qubit as the new
  /// most-significant bit commutes with any gate on the qubits below it.
  void addQubitToState() override {}

  /// The base bounds a state vector's dimension, 2**n, and throws past 63 qubits, where
  /// its index would overflow. A tensor network has no such dimension, and that bound
  /// would stop it short of the widths it exists for. The value feeds only NVQIR's gate
  /// statistics, which a simulator that is not a state vector never takes.
  std::size_t calculateStateDim(const std::size_t numQubits) override {
    if constexpr (kNetwork)
      return 0;
    return nvqir::CircuitSimulatorBase<Scalar>::calculateStateDim(numQubits);
  }

  void deallocateStateImpl() override {
    // Before the test below. The gates buffered here are the kernel's being let go,
    // whether or not a session began for it. CUDA-Q lets a kernel go without asking this
    // plugin for anything -- one it refuses once it has run, as explicit_measurements on
    // one that measures nothing; one observed through an operator that is all identity --
    // and with no session begun its gates stayed, to run ahead of the next kernel's.
    pending.clear();
    if (!sessionStarted)
      return;
    PythonCall gil;
    PyObject *r = callBridge("deallocate");
    Py_DECREF(r);
  }

  void setToZeroState() override {
    pending.clear();
    PythonCall gil;
    ensureSession();
    PyObject *r = callBridge("set_zero_state");
    Py_DECREF(r);
  }

  bool measureQubit(const std::size_t qubitIdx) override {
    syncToPython();
    PythonCall gil;
    PyObject *r = resetOnFailure(
        [&] { return callBridge("measure", "(n)", (Py_ssize_t)qubitIdx); });
    const long outcome = PyLong_AsLong(r);
    Py_DECREF(r);
    return outcome != 0;
  }

  void resetQubit(const std::size_t qubitIdx) override {
    syncToPython();
    PythonCall gil;
    PyObject *r = resetOnFailure(
        [&] { return callBridge("reset_qubit", "(n)", (Py_ssize_t)qubitIdx); });
    Py_DECREF(r);
  }

  cudaq::ExecutionResult sample(const std::vector<std::size_t> &qubitIdxs,
                                const int shots,
                                bool includeSequentialData) override {
    syncToPython();
    PythonCall gil;

    PyObject *qubits = PyList_New(qubitIdxs.size());
    for (std::size_t i = 0; i < qubitIdxs.size(); ++i)
      PyList_SET_ITEM(qubits, i, PyLong_FromSize_t(qubitIdxs[i]));

    cudaq::ExecutionResult result;

    // shots == 0 means *exact*, not "draw nothing". NVQIR's observe path rotates
    // each Pauli term into the Z basis and then asks for the expectation this way,
    // so drawing samples here would both fail (multinomial rejects n<=0) and answer
    // the wrong question.
    if (shots <= 0) {
      PyObject *exp = resetOnFailure(
          [&] { return callBridge("expectation_z_string", "(N)", qubits); });
      result.expectationValue = PyFloat_AsDouble(exp);
      Py_DECREF(exp);
      return result;
    }

    // (values, counts, per_shot) as int64 numpy arrays. The histogram is over
    // DISTINCT outcomes, which is normally far smaller than the shot count, so the
    // per-shot sequence is only fetched when CUDA-Q actually wants it.
    PyObject *triple = resetOnFailure([&] {
      return callBridge("sample", "(NiO)", qubits, shots,
                        includeSequentialData ? Py_True : Py_False);
    });
    if (!PyTuple_Check(triple) || PyTuple_Size(triple) != 3) {
      Py_DECREF(triple);
      throw std::runtime_error(
          "cuqml target: sample() must return (values, counts, per_shot)");
    }
    PyObject *pyValues = PyTuple_GetItem(triple, 0);  // borrowed
    PyObject *pyCounts = PyTuple_GetItem(triple, 1);
    PyObject *pyPerShot = PyTuple_GetItem(triple, 2);

    const std::size_t nQubits = qubitIdxs.size();
    // Up to 63 qubits an outcome is one packed int64, qubitIdxs[0] most significant. Past
    // that it fits no int64, so the bridge sends the distinct outcomes as rows of one
    // byte per qubit, and the per-shot sequence as indices into those rows.
    const bool asRows = nQubits > 63;
    auto format = [nQubits](int64_t packed) {
      std::string bits(nQubits, '0');
      for (std::size_t i = 0; i < nQubits; ++i)
        if ((packed >> (nQubits - 1 - i)) & 1)
          bits[i] = '1';
      return bits;
    };

    long long parityNet = 0;
    long long totalShots = 0;
    std::unordered_map<int64_t, std::string> rendered;

    {
      BorrowedBuffer values(pyValues, "sample values");
      BorrowedBuffer counts(pyCounts, "sample counts");
      const int64_t *c = counts.as<int64_t>();
      const std::size_t nDistinct = counts.count<int64_t>();
      if ((std::size_t)values.bytes() !=
          nDistinct * (asRows ? nQubits : sizeof(int64_t)))
        throw std::runtime_error(
            "cuqml target: sample() returned values that do not match its counts");

      // One string per distinct outcome, not one per shot.
      for (std::size_t i = 0; i < nDistinct; ++i) {
        std::string bits;
        if (asRows) {
          const uint8_t *row = values.as<uint8_t>() + i * nQubits;
          bits.assign(nQubits, '0');
          for (std::size_t j = 0; j < nQubits; ++j)
            if (row[j])
              bits[j] = '1';
        } else {
          bits = format(values.as<int64_t>()[i]);
        }
        result.counts[bits] += (std::size_t)c[i];
        int ones = 0;
        for (char ch : bits)
          ones += (ch == '1');
        parityNet += ((ones % 2 == 0) ? 1 : -1) * c[i];
        totalShots += c[i];
        if (includeSequentialData)
          rendered.emplace(asRows ? (int64_t)i : values.as<int64_t>()[i], std::move(bits));
      }
    }

    if (includeSequentialData && pyPerShot != Py_None) {
      BorrowedBuffer perShot(pyPerShot, "sample per-shot data");
      const int64_t *p = perShot.as<int64_t>();
      const std::size_t n = perShot.count<int64_t>();
      result.sequentialData.reserve(n);
      for (std::size_t i = 0; i < n; ++i)
        result.sequentialData.push_back(rendered[p[i]]);
    }

    Py_DECREF(triple);

    // A shots-based observe reads its expectation from here, so fill it in rather
    // than letting it default to 0.0.
    if (totalShots > 0)
      result.expectationValue = static_cast<double>(parityNet) / totalShots;
    return result;
  }

  /// Refuse noise rather than warn about it.
  ///
  /// The base class logs "Applying noise is not supported on {} simulator" and then
  /// carries on, which produces a *noiseless* result wearing a noisy label -- easy
  /// to lose in a log, and wrong in precisely the way this project's measurement
  /// rules exist to prevent. cuqml ships no density-matrix or trajectory kernels at
  /// all, so there is nothing to degrade to.
  void applyNoiseChannel(const std::string_view gateName,
                         const std::vector<std::size_t> &controls,
                         const std::vector<std::size_t> &targets,
                         const std::vector<double> &params) override {
    if (!cudaq::getExecutionContext() || !getNoiseModel())
      return;
    // Thrown from inside the base's flush, the kernel's gates part in its queue and part
    // buffered here. Where CUDA-Q then skips the end of the execution -- cudaq.get_state
    // does -- nothing let them go, and the next kernel ran behind them. So the refusal
    // leaves what a failed sync leaves: nothing.
    {
      PythonCall gil;
      resetAfterFailure();
    }
    throw std::runtime_error(
        "cuqml target: noisy simulation is not supported. cuqml ships no "
        "noise-channel kernels for either of its targets, so there are no "
        "density-matrix or trajectory kernels to run. Use a CUDA-Q "
        "target built for it, such as 'density-matrix-cpu', or the 'nvidia' "
        "target's trajectory noise.");
  }

  std::unique_ptr<cudaq::SimulationState> getSimulationState() override {
    syncToPython();
    PythonCall gil;

    // The returned array owns the only host copy; CuQMLSimulationState keeps it
    // alive and reads it in place rather than copying again.
    PyObject *amps = resetOnFailure([&] { return callBridge("amplitudes"); });
    try {
      return std::make_unique<CuQMLSimulationState>(amps, nQubitsAllocated);
    } catch (...) {
      Py_DECREF(amps);
      throw;
    }
  }

  std::unique_ptr<cudaq::SimulationState>
  createStateFromData(const cudaq::state_data &) override {
    throw std::runtime_error(
        "cuqml target: initialising a simulation from user-provided state data is "
        "not supported yet.");
  }

public:
  /// A custom operation, queued as the base queues it and then marked as one.
  ///
  /// The base queues it among the named gates, under the name it was registered with,
  /// and a queued task says nothing of where it came from. So the queue is drained into
  /// `pending` on both sides of the base's call, and what the second drain appends is
  /// this operation. Counted after that call, not before it: where the operation acts
  /// on a qubit already measured the base samples first, which hands `pending` over.
  void applyCustomOperation(const std::vector<std::complex<double>> &matrix,
                            const std::vector<std::size_t> &controls,
                            const std::vector<std::size_t> &targets,
                            const std::string_view customName) override {
    flushGateQueue();
    nvqir::CircuitSimulatorBase<Scalar>::applyCustomOperation(matrix, controls, targets,
                                                              customName);
    const std::size_t first = pending.size();
    flushGateQueue();
    for (std::size_t i = first; i < pending.size(); ++i)
      pending[i].custom = true;
  }

  /// Seed every draw the simulator makes.
  ///
  /// The base class defines this as a do-nothing default, so a backend that does not
  /// override it accepts `cudaq.set_random_seed` and silently ignores it -- results stay
  /// unreproducible with no error anywhere. The amplitudes live on the Python side, and
  /// so does every draw taken from them, so the seed is forwarded there and installed on
  /// one torch generator that every collapse, reset, shot and sampled expectation reads.
  ///
  /// CUDA-Q 0.16 delivers one `cudaq.set_random_seed` to the simulator on each of its
  /// threads: first on the thread that called it, which holds the GIL, then on its own
  /// while that one waits. Taking the GIL there would wait on the thread that waits on
  /// it, so a repeat of the seed just forwarded, from a thread without the GIL, is that
  /// seed already installed. A seed set again from Python still reaches the bridge, and
  /// resets the generator.
  void setRandomSeed(std::size_t seed) override {
    {
      std::lock_guard lock(seedMutex);
      if (Py_IsInitialized() && !PyGILState_Check() && forwardedSeed == seed)
        return;
    }
    PythonCall gil;
    PyObject *r = callBridge("set_random_seed", "(n)", (Py_ssize_t)seed);
    Py_DECREF(r);
    std::lock_guard lock(seedMutex);
    forwardedSeed = seed;
  }

  /// Whether this build answers <H> for a whole observable itself.
  ///
  /// The tensor network does, as CUDA-Q's own tensornet does. Otherwise NVQIR rotates
  /// the one circuit into each term's basis and back, so every term arrives on a gate
  /// list of its own -- the kernel's, plus every earlier term's rotation and its undo --
  /// where a term's network needs the kernel's gates alone. Exact observe only: with
  /// shots requested, NVQIR's own path samples each term, drawn as cudaq.sample's are.
  bool canHandleObserve() override {
    if constexpr (!kNetwork)
      return false;
    const auto *context = cudaq::getExecutionContext();
    return !context || context->shots == 0 ||
           context->shots == static_cast<std::size_t>(-1);
  }

  /// <psi|H|psi>, with each term's value kept under its id, as NVQIR's term-by-term
  /// path keeps it, so `result.expectation(term)` reads the same either way.
  cudaq::observe_result observe(const cudaq::spin_op &op) override {
    if constexpr (!kNetwork)
      return nvqir::CircuitSimulatorBase<Scalar>::observe(op);
    syncToPython();
    PythonCall gil;

    // The identity's coefficients are summed here; every other term goes to the bridge
    // as (paulis, qubits), and its id and coefficient wait for its value.
    double sum = 0.0;
    std::vector<std::string> ids;
    std::vector<double> coefficients;
    PyObject *terms = PyList_New(0);
    for (const auto &term : op) {
      const double coefficient = term.evaluate_coefficient().real();
      std::string word;
      PyObject *qubits = PyList_New(0);
      for (const auto &factor : term) {
        const auto pauli = factor.as_pauli();
        if (pauli == cudaq::pauli::I)
          continue;
        word += pauli == cudaq::pauli::X ? 'X' : pauli == cudaq::pauli::Y ? 'Y' : 'Z';
        PyObject *qubit = PyLong_FromSize_t(factor.target());
        PyList_Append(qubits, qubit);
        Py_DECREF(qubit);
      }
      if (word.empty()) {
        sum += coefficient;
        Py_DECREF(qubits);
        continue;
      }
      PyObject *entry = Py_BuildValue("(sN)", word.c_str(), qubits);
      PyList_Append(terms, entry);
      Py_DECREF(entry);
      ids.push_back(term.get_term_id());
      coefficients.push_back(coefficient);
    }

    PyObject *values = resetOnFailure([&] { return callBridge("observe", "(N)", terms); });
    if (!PyList_Check(values) || PyList_Size(values) != (Py_ssize_t)ids.size()) {
      Py_DECREF(values);
      resetAfterFailure();
      throw std::runtime_error(
          "cuqml target: observe() must return one value per non-identity term");
    }
    std::vector<cudaq::ExecutionResult> results;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const double value = PyFloat_AsDouble(PyList_GetItem(values, i));
      results.emplace_back(cudaq::CountsDictionary{}, ids[i], value);
      sum += coefficients[i] * value;
    }
    Py_DECREF(values);
    return cudaq::observe_result(sum, op, cudaq::sample_result(sum, results));
  }

  std::string name() const override {
    return std::string("cuqml-") + CUQML_METHOD + "-" + CUQML_PRECISION;
  }

  NVQIR_SIMULATOR_CLONE_IMPL(CuQMLCircuitSimulator)
};

} // namespace

NVQIR_REGISTER_SIMULATOR(CuQMLCircuitSimulator, CUQML_SIMULATOR_NAME)
