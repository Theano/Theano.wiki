This page try to put in one place information about making a server that will use Theano.

Mailing list thread [Advice on Theano as a webservice](https://groups.google.com/forum/#!topic/theano-users/qb4DAm3AGZI)

Peoples used [ZeroMQ](http://zeromq.org/)

[Machine translation demp](http://www.google.com/url?q=http%3A%2F%2Flisa.iro.umontreal.ca%2Fmt-demo&sa=D&sntz=1&usg=AFQjCNGl2gLU-xOk1oN3sgkMOopJUpijoA) (used [celery](http://www.celeryproject.org/), [code](https://www.google.com/url?q=https%3A%2F%2Fgithub.com%2Fbartvm%2FGroundHog%2Ftree%2Fweb_demo%2Fexperiments%2Fnmt%2Fweb-demo&sa=D&sntz=1&usg=AFQjCNHDiyvJcQ53zutrvRDj1MC4DBGyxw))

[Manual conversion to Javascript](https://github.com/vdumoulin/morphing_faces) (could be useful as an example)

### Theano implementation note

* Theano function aren't thread safe. If you use threads, only 1 threads at a time can use a given Theano function. You can use a lock around a Theano function to serialize access or use one copy of the function per threads via `import copy; copy.copy(f)`
* Theano compilation time can be significant, so you probably do not want to recompile the Theano function at each request. This can be done with a fixed thread pool instead of creating new function every time.
* If you do not want to import your full model on the server, you can pickle the Theano function and just unpickle it on the server. To make this even faster, you can reuse the old optimized graph from the pickle with the Theano flags [reoptimize_unpickled_function](http://deeplearning.net/software/theano/library/config.html#config.reoptimize_unpickled_function)
```
import cPickle
# To dump
f = theano.function(...)
with fd as open("fct.pkl", 'w'):
    cPickle.dump(f, fn, -1)
# to load
f2 = cPickle.load(open("fct.pkl", "r"))
```
* The server will need a compiler that Theano can use (even if you unpickle) most of the time. This is because Theano generate C code during Theano function compilation. We cache that compilation, so it would be done only the first time. If you do not want that, you could copy the compiledir to the servers or compile the Theano function in the master version of the VM/container. Theano currently do not help on that. Do not forget that by default Theano won't reuse already compiled module if they are ``too old``. To tell Theano to reuse older c module, use the Theano flag [cmodule.age_thresh_use](http://deeplearning.net/software/theano_versions/dev/library/config.html#config.config.cmodule.age_thresh_use) (new since December 21th 2016).
* A possible long term solution is to have [Theano generate a shared library](https://github.com/Theano/Theano/issues/2722). This would request no [partial] recompilation, linker, c code generation/compilation.