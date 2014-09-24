# Theano 中文安装指南
---

## 安装前准备:

1. 安装[Python](www.python.org): 2.x版本.
  
2. 安装[pip](https://pypi.python.org/pypi/pip), Python的依赖包安装和管理工具. 
 
3. 安装[MinGW](http://www.mingw.org/wiki/Getting_Started)并升级gcc, 有可能需要更新gcc到4.7.x 或者以上的版本来避免一些编译错误, 如果需要更新可以打开MinGW后使用下列命令更新.

    `% mingw-get update`  
    `% mingw-get upgrade gcc`   
    `# this is also needed or you it will not find cc1plus.exe`   
    `% mingw-get upgrade g++`  
    `# we also need Fortran for building BLAS`  
    `mingw-get install gcc-fortran`  

4. 安装任意一个Python Distribution 或者不安装: Python Distribution是集成了诸多依赖包的Python版本, 如果你拥有一定的支付能力可购买Commercial版本或者凭身份获取免费的Academic版本证书, 如果不具备以上两种资格, 推荐安装AnacondaCE版本.
 
* [Enthought Python Distribution (EPD)](http://enthought.com/products/epd.php)
* [AnacondaCE](http://www.continuum.io/downloads)
* [Canopy](https://enthought.com/products/canopy/)
* [Python(x,y)](pythonxy.com)

5. 如果没有安装以上Distribution, 请使用pip安装Numpy和Scipy  
`pip install numpy`  
`pip install scipy`

## 安装Theano

1. 基础发行版本安装:

`pip install theano`

2. 最新版本安装:(需要[git](http://git-scm.com/download))

`# Use Git Bash Shell`  
`git clone git://github.com/Theano/Theano.git`  

并且将Theano的文件夹目录添加(或编辑)到PYTHONPATH 环境变量中去, 并且重启命令行窗口, 使用如下命令查看是否安装成功:

`Return Theano Directory`  
`C:\Users\login>echo %PYTHONPATH%`

3. 然后在你的根目录(e.g., C:\Users\<you></you>\), 创建一个叫做.theanorc 文件, 并编辑其内容为:    
`[blas]`  
`ldflags =`  
`# ldflags = -lopenblas # placeholder for openblas support` 

如果在运行Theano的时候产生_error: ‘assert’ was not declared in this scope_, 则需要再添加如下内容:  
`[gcc]`  
`cxxflags = -IC:\MinGW\include`  
 
## 使用GPU(仅在Visual Studio 下运行):

1. 安装[Cuda](http://www.nvidia.cn/object/cuda_get_cn_old.html):

* The Developer Drivers (32-bit on 32-bit Windows, 64-bit on 64-bit Windows).  
* The CUDA Toolkit (32-bit even if your Windows is 64-bit, as it must match your Python installation).  
* The GPU Computing SDK (32-bit as well). 

2. 安装Visual Studio(或者Visual C++)

3. 根据Nvidia 网站的_CUDA Getting Started Guide_, 利用Visual Studio编译Cuda代码. (如果这一步没有成功, Theano将可能不能编译GPU代码). 

4. 编辑Theano的配置文件, 添加如下内容:(具体内容应当对应你的Python版本和VS版本做适当修改)

`[nvcc]`  
`flags=-LC:\Python26\libs`  
`compiler_bindir=C:\Program Files (x86)\Microsoft Visual Studio 10.0\VC\bin`  

5. 使用Visual Studio命令行工具(在“Visual Studio Tools”文件夹下). 在Python中运行_"import theano.sandbox.cuda"_. 将会编译第一个Cuda文件, 并且没有错误产生.

简单测试GPU计算: 首先编辑Theano的配置文件:

`[global]`  
`device = gpu`  
`floatX = float32`  

然后运行theano/misc/check_blas.py测试文件.

6. 相关推荐: PyCuda, OpenCL

## FAQ:

### If any questions about this page, contact: xljroy@gmail.com