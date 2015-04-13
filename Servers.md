This page try to put in one place information about making a server that will use Theano.

Mailing list thread [Advice on Theano as a webservice](https://groups.google.com/forum/#!topic/theano-users/qb4DAm3AGZI)

Peoples used [ZeroMQ](http://zeromq.org/)

[Machine translation demp](http://www.google.com/url?q=http%3A%2F%2Flisa.iro.umontreal.ca%2Fmt-demo&sa=D&sntz=1&usg=AFQjCNGl2gLU-xOk1oN3sgkMOopJUpijoA) (used [celery](http://www.celeryproject.org/), [code](https://www.google.com/url?q=https%3A%2F%2Fgithub.com%2Fbartvm%2FGroundHog%2Ftree%2Fweb_demo%2Fexperiments%2Fnmt%2Fweb-demo&sa=D&sntz=1&usg=AFQjCNHDiyvJcQ53zutrvRDj1MC4DBGyxw))

[Not sure what it does, but was told it do it.](https://github.com/vdumoulin/morphing_faces)

### Theano implementation note

Theano function aren't thread safe. If you use threads, only 1 threads at a time can use a given Theano function. You can use a lock around a Theano function to serialize access or use one copy of the function per threads via `import copy; copy.copy(f)`