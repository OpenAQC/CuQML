// The one question this extension puts to CUDA-Q: does it hold a noise model?
//
// Area key: `noise`.  This translation unit is self-contained; it is exposed through
// `register_noise`.
//
// It is CUDA-Q's C++ `get_platform().get_noise()`, as the two calls it is made of, and the
// address that comes back is only compared with null: nothing here owns the model. Both
// calls are looked up by name in the libcudaq.so the process has loaded, so this needs no
// CUDA-Q header and no link line, and a CUDA-Q that offers neither is refused by name.
//
// It is compiled, and a plain CPython function where every other symbol of the module is
// pybind11's, because of where it runs: first in every batched call, between one call's
// kernel launches and the next's, where a call path runs cold. Measured there, pybind11's
// dispatch about doubled what the question costs, and two foreign calls through ctypes
// cost several times as much.

#include <pybind11/pybind11.h>

#include <dlfcn.h>

#include <cstddef>

namespace {

using Platform = void *(*)();
using Held = const void *(*)(void *, std::size_t);

Platform platform = nullptr;
Held held = nullptr;

PyObject *noise_held(PyObject *, PyObject *) {
    if (held == nullptr) {
        void *lib = dlopen("libcudaq.so", RTLD_NOW);
        void *p = lib ? dlsym(lib, "_ZN5cudaq26getQuantumPlatformInternalEv") : nullptr;
        void *h = lib ? dlsym(lib, "_ZN5cudaq16quantum_platform9get_noiseEm") : nullptr;
        if (p == nullptr || h == nullptr) {
            const char *why = dlerror();
            return PyErr_Format(
                PyExc_RuntimeError,
                "cuqml: a batched call asks CUDA-Q whether it holds a noise model, through "
                "cudaq::getQuantumPlatformInternal() and cudaq::quantum_platform::get_noise("
                "std::size_t) in libcudaq.so, and this CUDA-Q does not offer them: %s",
                why ? why : "no such symbol");
        }
        platform = reinterpret_cast<Platform>(p);
        held = reinterpret_cast<Held>(h);
    }
    return PyBool_FromLong(held(platform(), 0) != nullptr);
}

PyMethodDef methods[] = {
    {"noise_held", noise_held, METH_NOARGS, "Whether CUDA-Q holds a noise model"},
    {nullptr, nullptr, 0, nullptr}};

}  // namespace

void register_noise(pybind11::module &m) {
    if (PyModule_AddFunctions(m.ptr(), methods) != 0)
        throw pybind11::error_already_set();
}
