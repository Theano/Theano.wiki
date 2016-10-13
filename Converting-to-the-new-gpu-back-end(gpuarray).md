This page describe how to use the new gpu back-end instead of the current/old one.

- Install [libgpuarray](http://deeplearning.net/software/libgpuarray/)
- Use [Theano dev version](http://www.deeplearning.net/software/theano/install.html#bleeding-edge-install-instructions)
- Use device=cuda or cuda0, ... instead of gpu.
- conv3d2d, dnn_conv3d: use the new 3d abstract conv: theano.tensor.nnet.conv3d()
- ddn_conv2d: use the 2d abstract conv: theano.tensor.nnet.conv2d()
- grep for "import theano.sandbox.cuda" in your files.
   - If you find such import, they will need to be converted. In many cases, you can stop using a gpu interface and use the CPU interface. This will make your code work with CPU and both GPU back-end.
   - Now all [convolution are available on the CPU](http://deeplearning.net/software/theano/library/tensor/nnet/conv.html)
   - Now most [pooling have most implementation on the CPU](http://deeplearning.net/software/theano/library/tensor/signal/pool.html) (except 3d pooling that is in a PR)
   - If others, check in the CPU interface, otherwise, you can probably change `theano.sandbox.cuda` to `theano.gpuarray`
- Check that it still train and have the same speed (we don't expect problems, but it is better to be safe!)

What to expect? 
- Maybe a small run time speed up.
- A compilation speed up.
- Support for multiple dtype including [float16](https://github.com/Theano/Theano/issues/2908) for many ops.