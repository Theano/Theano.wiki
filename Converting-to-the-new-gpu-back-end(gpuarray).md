This page describes how to use the new gpu back-end instead of the current/old one.

- Installation:
    - Install [libgpuarray](http://deeplearning.net/software/libgpuarray/)
    - Use Theano last release (0.9) [Theano dev version](http://www.deeplearning.net/software/theano/install.html#bleeding-edge-install-instructions)
    - Both are available with conda `conda install theano pygpu`
- Use `device=cuda` or `cuda0`, ... instead of `gpu`.
- If you use: `conv3d2d`, `dnn_conv3d`, use the new 3d abstract conv: `theano.tensor.nnet.conv3d()`
- If you use: `dnn_conv2d`: use the 2d abstract conv: `theano.tensor.nnet.conv2d()`
- If you use: `dnn_pool`: use the new 3d pooling interface. (It wasn't useful for 2d pooling): `theano.tensor.signal.pool.pool_{2d,3d}`
- If you use: `dnn_batch_normalization_train()` or `dnn_batch_normalization_test()`, use `theano.tensor.nnet.bn.batch_normalization_{train,test}` instead.
- grep for "`import theano.sandbox.cuda`" in your files.
   - If you find such import, they will need to be converted. In many cases, you can stop using a gpu interface and use the CPU interface. This will make your code work with CPU and both GPU back-end.
   - Now all [convolution are available on the CPU](http://deeplearning.net/software/theano/library/tensor/nnet/conv.html)
   - Now all [pooling are available the CPU](http://deeplearning.net/software/theano/library/tensor/signal/pool.html)
   - If others, check in the CPU interface, otherwise, you can probably change `theano.sandbox.cuda` to `theano.gpuarray`
- Check that it still train and have the same speed (we don't expect problems, but it is better to be safe!)
- The new Theano backend uses `config.gpuarray.preallocate` for GPU memory allocation. It is purposeless for the old backend([CUDA backend](http://deeplearning.net/software/theano_versions/dev/tutorial/using_gpu.html#cuda)).
- Likewise, CUDA backend uses `config.lib.cnmem` for GPU memory allocation. 

What to expect? 
- Maybe a small run time speed up.
- Maybe a run time slow down if you are using one of the op not yet ported (we did 98+%)
- A compilation speed up.
- Support for multiple dtype including [float16](https://github.com/Theano/Theano/issues/2908) for many ops.
- cuDNN RNN wrapper (It need that you use it manually)
- float16 for storage (computation in float32 for now, so work even on non Pascal GPU) See https://github.com/Theano/Theano/issues/2908 for exact status.

