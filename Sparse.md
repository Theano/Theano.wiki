[Another list of sparse software](https://www.cise.ufl.edu/research/sparse/)

| Name     | Format*        | Platform  | Code/URL |
| -------- |:-------------:|:-----:| ---- |
| deepnet  | csr or csc, not sure. | GPU | [SparseDot](https://github.com/nitishsrivastava/deepnet/blob/master/cudamat/cudamat_kernels.cu#L370) dot(sparse, dense(fortran))->dense(fortran) |
| CUSPARSE | coo, csr, csc, ell/hyb and blocked csr |   GPU | [Doc](https://developer.nvidia.com/cusparse) |
| CUSP | coo, csr, dia, ell, hyb | GPU | [Doc](https://developer.nvidia.com/cusp)
| Theano   | csr, csc  | CPU (GPU in development) | [Doc](http://www.deeplearning.net/software/theano/tutorial/sparse.html)
| PyCUDA | ? | GPU | [sparse matrix-vector multiplication(spmv) and linear system solving code](http://documen.tician.de/pycuda/misc.html?highlight=sparse)
| SciPy    | csr, csc, bsr, coo, dia, dok, lil |    CPU | [Doc](http://docs.scipy.org/doc/scipy/reference/sparse.html) |
| MKL sparse | csr, csc, coo, dia, sky, bsr | CPU | [Overview](http://software.intel.com/en-us/articles/intel-mkl-sparse-blas-overview)
| Julia | csc | CPU |[Doc](http://docs.julialang.org/en/latest/stdlib/sparse/)
| Boost sparse | ? | CPU | [Doc](http://www.boost.org/doc/libs/1_39_0/libs/numeric/ublas/doc/matrix_sparse.htm)

Format:
* bsr: Block Sparse Row matrix. This format is similar to the CSR format. Nonzero entries in the BSR are square dense blocks.
* coo: A sparse matrix in COOrdinate format.
* csc: Compressed Sparse Column matrix
* csr: Compressed Sparse Row matrix
* dia: Sparse matrix with DIAgonal storage
* dok: Dictionary Of Keys based sparse matrix.
* lil: Row-based linked list sparse matrix
* sky: Skyline format. Used for storing triangular factors in various LU decompositions.
* ell: ?
* hyb: ?