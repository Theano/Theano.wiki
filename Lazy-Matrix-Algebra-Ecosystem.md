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

### <a href=http://sympy.org/en/index.html>SymPy</a>

### <a href=http://https://github.com/dagss/oomatrix>oomatrix</a>

### <a href=https://github.com/jaberg/TheanoLinear</a>

### <a href=http://pchanial.github.com/pyoperators/>PyOperators</a>

### <a href=http://eigen.tuxfamily.org/index.php?title=Main_Page>Eigen</a>
Eigen provides templated C++ linear algebra. Example?

### <a href=http://cython.org>Cython></a>

### <a href=http://mathema.tician.de/software/pycuda>PyCUDA></a>

### <a href=http://mathema.tician.de/software/pyopencl>PyOpenCL></a>

### <a href=http://github.com/numba/numba>Numba</a>

### <a href=https://github.com/jaberg/pyautodiff>PyAutoDiff</a>
