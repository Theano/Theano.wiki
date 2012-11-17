Following on discussion from theano-dev "SymPy and BLAS/LAPACK" around October 2012, this page tries to put together some of the projects that have some overlap with Theano, or which Theano should use.


### <a href=http://deeplearning.net/software/theano>Theano</a>
Provides:
* Op, Type, Apply, Variable data structures for describing large expression graphs.
* numpy-based implementations for almost all expressions
* almost-standalone C implementations for many expressions
* CUDA-based implementations for many expressions
* FunctionGraph and graph transformations for fast execution, some improved numerical stability
* inference: dtype and ndim, shape in many cases, constant value propagation. "hint" mechanism propagates positive semi-definite flag in some cases to identify where Cholesky can be used for inverse and determinant.
* uses custom CUDA stack for driving single GPU, configured at import-time (yuck)

### <a href=http://numpy.scipy.org/>NumPy</a>

* Provides `ndarray`, a data structure for IO with Python code.
* Provides implementations for most user-facing / default theano Ops.

### <a href=http://scipy.org/>SciPy</a>

* Provides python access to a subset of BLAS and LAPACK.

### <a href=http://sympy.org/en/index.html>SymPy</a>

Provides

* High level interface to matrix expressions
* Logical inferences on matrix properties (symmetry, definiteness, ...)
* Symbolic representation of BLAS and LAPACK computations and code generation (in progress)
* Pretty/latex printing
* Scalar simplification

### <a href=http://https://github.com/dagss/oomatrix>oomatrix</a>

### <a href=https://github.com/jaberg/TheanoLinear</a>

### <a href=http://pchanial.github.com/pyoperators/>PyOperators</a>


### <a href=http://eigen.tuxfamily.org/index.php?title=Main_Page>Eigen</a>
* provides templated C++ linear algebra.
* How? Example?

### <a href=http://cython.org>Cython</a>
* Compiler for marked-up Python to C.
* Excels at C-like Python working on numpy arrays.
* I don't think it can output standalone C.

### <a href=http://mathema.tician.de/software/pycuda>PyCUDA</a>
* Wraps CUDA API (see below) and provides Python data structures for CUDA.
Andreas (maintainer) would prefer to deprecate this in favor of PyOpenCL, I believe.

### <a href=http://mathema.tician.de/software/pyopencl>PyOpenCL</a>
* Wraps OpenCL API (see below) and provides Python data structures for OpenCL.

### <a href=http://github.com/numba/numba>Numba</a>
* Converts looping scalar python code into fast LLVM implementation.

### <a href=https://github.com/jaberg/pyautodiff>PyAutoDiff</a>
* Converts simple numpy-based Python into Theano.

### <a href=https://developer.nvidia.com/cuda-downloads>CUDA</a>
* Fast math primitives, FFTs and BLAS operations for NVidia GPUs.

### <a href=http://developer.amd.com/tools/hc/appmathlibs/Pages/default.aspx>ATI/AMD libs</a>
* Fast math primitives, FFTs and BLAS operations for ATI GPUs.

### <a href=http://ispc.github.com/>Intel SPMD Compiler</a>
* Uses CUDA-like programming style to program new multicore Intel CPUs.

### <a href=http://www.makotemplates.org/>Mako</a>
* Fast templating engine. Theano should use this (or similar) for generating code, but does not. Another alternative is <a href=http://jinja.pocoo.org/>Jinja2</a>.

### <a href=http://www.khronos.org/opencl/>OpenCL</a>
* Standard API for programming heterogeneous systems by applying kernels to data buffers. ATI uses this as main GPGPU strategy. Nvidia also supports it. PyOpenCL wraps any implementation of this API.


### <a href=http://code.google.com/p/copperhead/>Copperhead</a>
* CUDA kernel generator from pretty normal-looking Python code.

### <a href=https://github.com/ContinuumIO/blaze>Blaze</a>
* Unreleased lazy retargetable expression evaluation engine from Continuum Analytics.

