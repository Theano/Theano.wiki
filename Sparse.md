[Another list of sparse software](https://www.cise.ufl.edu/research/sparse/)

| Name     | Format*        | Platform  | Code/URL |
| -------- |:-------------:|:-----:| ---- |
| deepnet  | Nitish Srivastava | GPU | [SparseDot](https://github.com/nitishsrivastava/deepnet/blob/master/cudamat/cudamat_kernels.cu#L370) |
| CUSPARSE | NVIDIA      |   GPU | XXX |
| SciPy    | csr, csc, bsr, coo, dia, dok, lil |    CPU | [Doc](http://docs.scipy.org/doc/scipy/reference/sparse.html) |
| Theano   | csr, csc  | CPU (GPU in development) | [Doc](http://www.deeplearning.net/software/theano/tutorial/sparse.html)
| PyCUDA | ? | GPU | [sparse matrix-vector multiplication(spmv) and linear system solving code](http://documen.tician.de/pycuda/misc.html?highlight=sparse)

Format:
* bsr: Block Sparse Row matrix
* coo: A sparse matrix in COOrdinate format.
* csc: Compressed Sparse Column matrix
* csr: Compressed Sparse Row matrix
* dia: Sparse matrix with DIAgonal storage
* dok: Dictionary Of Keys based sparse matrix.
* lil: Row-based linked list sparse matrix