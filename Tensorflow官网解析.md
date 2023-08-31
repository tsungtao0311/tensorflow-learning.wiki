# Welcome to Tsungtao tensorflow-learning wiki!
## 一、 Tensorflow 指南之基础知识部分
### 1 - 模块/层/模型简介

![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/5a65e581-d35a-4e88-9658-eadbd129c7c6)

该部分的中文解释还是很到位的。前向传播中的“一个在张量上”的张量既是整个神经网络的Input数据，第0轴是数据样本个数的维度，第1轴是数据的特征维度（说明：每个特征可能是多维度的，比如RGB颜色）第二句话的变量，其实就是整个网络需要被训练的Weight，在TF中是Variables。需要在训练中实时被更新的。
***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/e66582e7-236b-4281-b71b-32c08209c21b)
简单的说一下这里的"x.shape[-1]",就是取出input X的最后一维的Size，其实就是属性的Size，因为要做矩阵乘法，X@W（不是X*W），所以X的纵轴维度要和W的横轴维度Size相同，其实也就是整个网络的输入维度。
***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/92358974-23b2-4624-b5b6-ca20bb355320)
这个参数值“my_checkpoint”其实是CKPT保存文件的分片名称，不是路径，该命令默认在执行当前路径。如果需要指定路径请参考如下：
Windows OS：  
> chkp_path = "C:/Users/Administrator/tensorflow-learning/ckpt_repo/test"

> checkpoint = tf.train.Checkpoint(model=my_model)

> checkpoint.write(chkp_path)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/753db8d2-ccb8-44ed-8fd9-3afbec490739)
tf.summary.create_file_writer()
> 创建并返回一个 SummaryWriter 对象，生成的日志将储存到logdir指定的路径中。

tf.summary.trace_on(graph=True, profiler=False)
> 在训练时使用 tf.summary.trace_on 开启 Trace，此时 TensorFlow 会将训练时的大量信息（如计算图的结构，每个操作所耗费的时间等）记录下来。在训练完成后，使用 tf.summary.trace_export 将记录结果输出到文件。

关于tf.summary部分请参考：
> https://zhuanlan.zhihu.com/p/102776848?utm_id=0
***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/cc24d6cd-aeb0-4c23-91e1-3ee774e4e1f6)
该步骤可能会出现“localhost 拒绝访问的问题”
Solution(两种)： 
> 1. 另外打开一个Tensor flow的Console，直接运行命令“tensorboard --logdir logs/func”
> 2. 将官网的命令修改为“%tensorboarf --logdir logs/func --port 6XXX”, 更换一个非6006的端口即可

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/a7cb1bc5-86a3-4e96-aa43-bf8e2a172c1b)
该方法不同于之前的 
new_model = MySequentialModule()
new_checkpoint = tf.train.Checkpoint(model=new_model)
new_checkpoint.restore(chkp_path)
以上这种方法是可以继续训练新的计算图和多态输入数据的，而当前的Saved_model.load则不行，只能使用已经存在的函数，如果input了多态并不存在的数据，则会报错
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/7ad760a5-7614-49c2-bd9f-7c68f0d1d2d8)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/75ea3990-9c6c-49d4-9636-74c77b995a91)
这个异常是因为输入数据的最后一维的Size是4，但是我们训练的模型要求输入维度是3，导致形状不匹配而报错。如果是（1，3）的话，是可以的。

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/07d4f58b-f5ba-459c-bcbc-56e5f5cdbd8d)
红色标记地方，似乎官网忽略了一个小细节，应该将Sample改为一下内容
> super().__init__(name=name, **kwargs) 

这样才能保证我们定义的Name起到作用，如下
> <tf.Variable '**my_model**/flexible_dense_11/w:0' shape=(3, 3) dtype=float32, numpy=

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/eb990c72-622e-41f1-bec0-58f3bfdaf281)
其中tf.keras.Input()函数解释如下
> https://www.w3cschool.cn/tensorflow_python/tensorflow_python-63xs2s6r.html

shape参数： 数据样本形状，不包含Batch大小。例如，shape=(32,)表示输入的数据将是32维的向量，None表示形状未知

***
### 2 - 训练循环
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/a453d913-3060-41b9-b5dd-d3bf6416910c)
该代码块在Anaconda环境执行时可能会出现以下问题
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/06035850-2d0a-49db-92b2-0e6c56a547fd)
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/533f46bd-b88b-429a-b0ea-e1c002b5167c)
解决办法如下两种：
> * 代码开头添加： import os   
                  os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
> * 在anaconda本地envs路径中找到Library/bin/ 下面的libiomp5md.dll将其改名

***
### 3 - 高级自动微分
本章内容涉及梯度裁剪，裁剪又设计到范数，范数的定义和理解参见本文最下面的参考链接：
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/83a9f6dd-5f15-4f24-be57-ff0014c9c8cc)

![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/32737345-6c97-4dab-9b5a-392fe51e4160)

![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/037b2aaf-873e-49ec-9506-95e045384f2e)


### 4 - 什么是范数：L0、L1、L2、....、Lp
原文链接：  
https://www.cnblogs.com/HOI-Yzy/p/17435192.html  
https://blog.csdn.net/zhaohongfei_358/article/details/122818616

梯度裁剪  
https://zhuanlan.zhihu.com/p/46894386?utm_id=0  
https://blog.csdn.net/lichaobxd/article/details/108615308

看一下这个实例的输出，直观理解一下 @tf.custom_gradient 的作用  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/789f46b6-ad2a-4e49-8671-20f85c1760b9)  
  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/b322bb91-96b0-4e26-9920-7b0be9143400)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/c234338e-43fc-4a74-9cf2-806409ccb656)  

这个tf.norm()默认求的是向量的二范数  
以上这套计算是简单的实现了“输入梯度正则化”，之前我们的梯度都是输出对所有网络参数的梯度计算，这里会发现首先是输出对输入的梯度计算，之后对结果进行了二范数的再计算，最后是用二范数对网络参数求梯度来更新网络参数。

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/478ad0e0-033f-4583-8603-fe0356c830cc)
  
这里的张量容器就是之前计算梯度的时候，求导对象的可以是Python Dictionary，这个dictionnary就是容器

***
### 5 - Ragged Tensor  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/55959333-fb28-4a99-9c49-7c271b1d46d7)  
https://blog.csdn.net/weixin_51589360/article/details/127705154  
tf.random.truncated_normal() 函数  
tf.random.truncated_normal(shape, mean, stddev, dtype=tf.float32, seed=None, name=None)
定义：截断产生正态分布的随机数，即随机数与均值的差值若大于两倍的标准差，则重新生成。  
* shape, 生成张量的维度
* mean, 均值
* stddev, 标准差
* dtype, 输出的类型
* seed, 一个整数，当设置后，每次生成的随机数都一样
* name, 操作名称（可选）  


tf.strings.to_hash_bucket_fast(input, num_buckets, name=None)  
把每个字（词）利用tf.strings.to_hash_bucket_fast进行hashing, 编码到一个具体索引（int）上. 就是用hash值编码字或词。


tf.nn.embedding_lookup()  
https://www.jianshu.com/p/6e61528acad9  

以上事例，用Normal手动构建一个字典表，之后简单用hash来索引每个字/词在表中的位置，之后用表值替换queary. 之后bigram也是类似操作，之后将两个embedding结合。

***
tf.Example  
https://tensorflow.google.cn/tutorials/load_data/tfrecord?hl=zh-cn  

***  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/73918b34-a339-478f-90fb-eb519e4c9bf1)  
这里的Dataset.map(tf.range)的作用是以[1，5，3，2，8]为每个新数据集的Range上限生成新的list.

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/d6a4d6b1-fd07-4ad1-a333-afc883a5a9ce)

***
### 6 - Tensorflow Numpy API  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/acee4bf9-fb8b-4cdf-bc16-4190b2440952)  
注意到，是从最后一个维度向前广播的，从最后一个维度对齐  

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/0c0bf38e-6a5b-4314-a2b7-dbac59085a27)

“Basic indexing” 例子： 因为0轴上确定了，所以整体ndim应该少一个维度，但是有在1轴上使用了tnp.newaxis添加了一个维度，多以保持总维度不变。  
“Advanced indexing”例子： 0轴确定，ndim减少一个维度，1轴上明确悬着了（0，0，1）,把0行重复两遍留下，再加上第1行。之后的tnp.asarray([0,1,1]),明确选着了之前二维数组的第0行第0个数，第1行第1个数，和第2行第1个数值。  

***  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/ad2b3dbc-cefe-44fd-a5ef-49913271f5da)
tnp.random.randn(1, 1000) 会产生一个二维数组， 1行1000列，1000个数值组成，那么这1000个数值中每个值出现的概率满足正态分布

***
## 二、 Keras Basic for Beginner
### 1 - 基本分类：对服装图像进行分类

***  
Fashion MNIST 数据集  
https://github.com/zalandoresearch/fashion-mnist

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/93a6cdb4-6948-47b2-aee4-56ac47bccbc9)

![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/9e500066-7fc2-4e83-8d76-fe6b1b49f65d)

***
### 2 - 电影评论文本分类  

***  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/6457a7da-3c7b-4ab2-89fa-868b89ac9fa3)

***  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/325202be-a2f7-4504-b89a-891620e69f11)  
这里Embedding的输入是（batch_size, pad_sequence后的统一评论长度）  

  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/38da4f80-4470-4a9f-99e1-5f726610f7aa)
  
通过以上截图可以发现，Embedding的作用是，使原来用一个整数来表示一个单词的表示方式变为用一个指定维度的向量表示一个词，TF里用16维来表示一个词，我的例子用4来表示一个词。  
原来用词在字典中的索引整数来表示一个评论，现在转为用词的嵌入向量来表示每个词（取代了词索引整数）的方式，就是Embedding要做的。  
但是我们要意识到的是，这个词嵌入向量是要通过Embedding 网络层，用数据训练出来的，不同的数据集会有不同的嵌入向量表示同一个词。针对特定的数据集，embedding训练出来的词嵌入向量才是在这个数据集上最合理的词表示。  
最终达到的效果是： 让变长的评论句子统一规范化为一个定长的向量。 这就是表示句子的嵌入向量。embedding层其实就是Keras预提供的把文本的词典向量转化为特定长度的嵌入向量的标准网络层。
***
### 3 - 使用 Keras 和 Tensorflow Hub 对电影评论进行文本分类

***  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/cef2869a-b74a-4867-bc1e-e8182663dc29)

![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/7a848f51-8ad6-4bdf-80c0-454eb70094f4)
  
这个问题的解决办法： 保证tensorflow-estimator 的版本号和tensorflow 一致  

![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/44842c04-6e19-4317-b9ad-20a4bf052da2)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/0865b983-4866-46e4-afc9-655dd5a2152c)

如果不能从网络在线获取模型，可以先独立下载到本地之后参考如下，解压后拷贝到程序所在目录：  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/6e1cf1b1-1a4a-4d22-913c-a67c57b113eb)  
这个Layer可以直接把不定长文本集转化为特定长度的嵌入向量集。  
这里要注意的是： tensorflow-hub Embedding输入层用到的数据集来之tensorflow_datasets, 输入数据的类型有别于之前keras datasets作为fit的输入。

***
### 4 - Basic regression: Predict fuel efficiency

***  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/f574887a-ca66-49bf-a6d1-95bad5045e51)  
dataset.sample()  以随机种子0为基础，随机Sample出来80%的数据  
之后把这sample出来的数据从dataset中删除（留下20%的原始数据）

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/965109e5-7a13-41ee-8e40-a9a24f97c690)  
例子中的column_names似乎对原始CSV数据集少了一列（用notepad++打开数据浏览时），但是用Excel打开时我们会发现，前8个数据列是在Excel的表格的第1列，而数据的第9列独立在Excel的第二列（因此单纯在column_names加一列是不能显示数据的第9列信息的）。我们可以用notepad++打开数据文件，之后替换掉第8列和第9列数据间的分隔符，比如用我们输入的空格替换，这样我们就能获得第9列的信息了。

***
### 5 - 过拟合与欠拟合

***  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/2f11f7a0-05e7-438d-a6d8-3b80cc7bba5f)
这段的意思理解：  如果我们有关于模式的所有数据，那么最严重的过拟合便是我们要找的目标函数，在拥有了足够多的数据时，过拟合时必要的。但是大多数情况下，找到并拥有所有数据时不可能的，我们只有一个部分的子集，但是子集的特征并不能Cover所有数据的真是特征，在这种情况下，我们需要正则化我们的子集数据，让我们的训练模型能够尽量找到这个子集的某些主要模式。  

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/c4303a25-0ae1-41c2-aec2-538722faa392)
这里的features形状是：(1000,28)的，所以features[0]只是取了第一个数据的28个feature而已。下面的features.numpy().flatten()是把(1000,28)打平，变为(28000,)的一个大向量。

***
### 6 - Keras Tuner简介

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/014203bf-1672-4343-93c5-b335a534914e)
其中astype是Numpy的一种数据类型转换的方法。所以参数部分是float32,如果转为tf.float32会提示没定义这种类型，因为numpy不支持TF的数据类型。

***
## 三、 Keras Advanced
### 1 - Funtional(函数式) API

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/2a4be70b-6d11-4b20-b2dc-121875815d28)
这步需要安装graphviz, 我的系统是Windows,到官网下载页面 https://graphviz.gitlab.io/download/  找到对应系统版本下载安装即可

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/98cb9f8b-1f56-44e6-9348-07d121b92b6d)
  
layers.Conv2D()或layers.Conv2Dtranspose()函数第一个参数是该层的输出的图片张数（多少张经过滑动窗口处理的图片，每张图片相当于深度网络的一个神经元节点，张数相当于每层神经元的个数），第二个参数就是滑动窗口的大小配置，例子中的3，在Conv2D的时候（encoder时候），28'*'28会压缩变为26'*'26，在Conv2DTranspose的时候，会26'*'26 decoder到28'*'28.  
这个例子也说明了，在函数API中，我们可以把已有的Model像layer一样使用，可以在一个Model中，把另一个Model看做一个layer进行嵌套定义。

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/415dee5f-b8ea-436c-bc04-befe52a67829)  
Sigmod, 用来将结果限定在0 ~ 1 之间，可以当作优先级，也可以理解为某种概率。
Softmax, 是结果是一个向量形式，向量的每个维度值是一个概率。这里可以理解为，它给出了每个部门应该接受这个工单的可能性，可能性这个概率最大的那个对应部门，就应该是理论上去处理工单的被分配的部门。

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/350b50c3-83ab-476e-8234-0c335de86613)  
我们只管看一下网络架构  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/0bb06fc8-94b3-4c51-a939-1537766b2391)  
函数原型是这样的：   concatenate(inputs, axis=-1, **kwargs)  默认是在最后一个维度上进行合并Inputs

***
你必须要知道CNN模型：ResNet  
https://zhuanlan.zhihu.com/p/31852747  
  
batchnormalization 标准化解读  
Batch Normalization 将神经网络每层的输入都调整到均值为 0，方差为 1 的标准正态分布，其目的是解决神经网络中梯度消失的问题  
https://www.cnblogs.com/GumpYan/p/13557687.html-  
https://www.cnblogs.com/huwj/p/10765114.html

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/0c7f3455-23c5-49e9-a9e0-346ab15f3c62)  
这里的 keras.utils.to_categorical()  将标签转为独热编码

***
### 2 - 使用内置方法进行训练和评估  

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/2fe3a6bb-6550-480c-aa7e-b53f141e4898)  
  
这里的tf.argmax(y_pred, axis=1), y_pred是one_hot编码的，axis=0是样本数量维，axis=1是单个样本预测的one_hot.做了这个argmax后变为[样本数 * 每个样本预测的类的索引]是一个（样本数，）形状的行向量，我们要转为（样本数，1）这样的列向量而已。  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/4a03aa62-c2d8-466f-9dac-11f1d32c4e2e)  
self.add_weight()这里通过add_weight方法来给true_positive进行初始化为0，这个方法可以初始化任意形状的Tensorflow, 这里初始化了一个单变量为零，这个值在之后的update_positive函数中会被实时更新，更新的方法为 assign_add, 这个方法是保证变量在网络计算中动态的可以被更新，是一个Variable可训练变量的更新方法。  
这个Metrics的最终输出其实就是统计一下y_pred和y_true相吻合的数据数量。

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/67deda26-f935-4e95-9b9f-a85c89d7167e)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/7a4ac449-47ca-45e1-9d56-e63847ad8b87)

***
### 3 - 通过子类化创建新的层和模型

***  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/1d32c424-1494-4a4a-9e2e-c0ca6b3dee6b)  

执行一次矩阵乘法运算，X的列数，要和Layer的Dim数相同。  
  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/c14f2d72-86de-49da-bc42-4da1c3fea5ac)


***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/07146b17-5088-41b9-ab89-14cbde6e2d8e)
  
做了类实例的两次累加操作，初始化为[0,0], 第一次后累加为[2，2]，再次累加后为[4,4].  因为是对同一个类实例的运算。

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/c14edb3d-924d-4314-a09f-a44901b860e0)
  
Dropout 网络层的工作原理  
https://blog.51cto.com/u_15834745/6023638  
  
VAE原理解析  
https://blog.csdn.net/weixin_42217488/article/details/108954885
***
### 4 - 保存和加载 Keras 模型

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/ff82cf9e-7e3e-4d5b-acf0-dd28b0e250c3)

***
原文需要注意的地方，这里重点记录一下  
  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/f5cbbc32-406e-4b7c-862a-afccdf87caea)

***
标准API中的model get_config方法是返回一个字典，用于之后的from_config调用生成Model的架构  

![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/61aa1804-3a7e-45cf-874f-b02d6d34e8fa)
  
在自定义的class Model的情况下，get_config放回的就是自定义的内容  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/b31627b6-5f16-4e1e-b4d6-01c84779bef6)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/6c1a9dc8-192c-4532-ba9c-55dc2a5c353d)
  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/019551dd-0a7e-4219-87d2-015d57747690)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/b26121a9-b396-43db-8e87-6586ab5cce79)
  
funtional_model.layers[3] 和 funtional_model.layers[-1]都表示的是最后一个Dense(5)的层。但是layers[-1].input是它的上一层，layers[-1].output才是Dense(5)本层。  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/26282370-7460-47d9-b8c6-bd3aefbae90c)
  
结构不同不能Load，即使不报错，实际也没有成功。有一部分结构相同，可以Load相同部分的Weights。结构不同，有不同的保存和恢复的方法。
***
### 5 - 使用预处理层

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/2738ddf8-8424-4426-b10f-157cfaccfb49)
  
图中如果使用了自定义 vocab映射表的话，就可以省略adapt调用。如果不采用自定义vocab参数构造的话，需要调用adapt来默认设置内部映射表。  

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/75a264df-832b-404e-bb1d-a5f3b50fb2d9)  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/292b7e62-7353-4f6b-8b16-f8b0fdde7093)  

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/8e904e90-5706-431a-807b-0ea38bd7ac31)m  
  
其中reshape((X, -1)) 该操作表示，除了第0维度，剩下所有维度总数保持不变的情况下，将剩下维度打平处理。例如 （5000，4，4，2） ->  (5000, 32)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/d063a5f4-5a49-4f9d-8781-e1462a71e49e)
  
在Adapt第一次调用后，内置的vacab已经固定了，我们用超纲词汇作为输入的时候，就会用[1,0,0,0,0,0] 来标记所有超纲词汇。在已经调用了adapt后，如果再次调用adapt是不能改变Vocab的  

![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/0809c00f-777f-4b32-8eed-245e833d6f74)

![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/b418928f-81e7-4f09-aa5b-6d24109bc3d5)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/0809400c-68a5-4063-a11e-2e98cc9214dc)
  
layers.Hashing()参数中num_bins 是哈希分桶（bucket）的个数，salt是随机种子参与Hash计算的额外输入参数。  

layers.CategoryEncoding(num_tokens=64, output_mode="multi_hot")  Num_token来确定每个转换后的tensor的特征长度大小（64，），后面的参数"multi_hot",因为多个不同的值都可能会Hash到一个bucket中，所以在每个Bucket向量中用不同的位来表示不同mapping过来的数值。  
如下所示  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/a0b9e80b-5bc8-425d-ad5c-06ef299979d7)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/bdaeccf3-ce6c-46bb-bf4f-5d0966a8eb93)
  
这里你会发现，文中先用text_vectorizer将字符串文本转换为字典索引向量，之后再把这个向量进行Embedding转换，将向量中的每个数值再Embedding为一个16大小的向量。
  
例如： ['a b c d e']  ->  [1,2,3,4,5] -> [ [0.22, 0.23, 0.55], [...],[...],[...],[0.35, 0.67, 0.84] ]  


***
### 6 - layers.TextVectorization()的n-grams参数使用
***  
n-gram = 1 的时候  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/2f4393ef-4c5b-455c-bfad-c42ac33e2676)
  
n-gram = 2 的时候  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/f36cb172-db6c-40aa-9fd2-86d9794aad85)
  
参考文档：  
https://github.com/microsoft/AI-For-Beginners/blob/main/lessons/5-NLP/13-TextRep/TextRepresentationTF.ipynb  

***
### 7 - 自定义 Model.fit 的内容  

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/6f11ed6e-a8e3-4f2d-b03f-27dfaf77399a)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/7fbbf8dc-96bb-44f6-b021-dca32d0d8208)

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/25c5ff99-5ed0-4ec0-bbdb-2593a4729689)

***
Conv2D与Conv2DTranspose 关于卷积与逆卷积  
https://blog.csdn.net/weixin_39190382/article/details/115710706  
  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/074f8a35-ae85-4404-ab82-db30d8ac7b53)
  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/edf0d390-1d7f-4dfd-977e-2897c4cf5794)
  
更正，此处卷积的变化公式有问题，卷积在padding=same的时候跟Kernel大小无关，Ho = Hi/S 向上取整即可。
(7,7) 经过第一个transpose后变为（14，14），经过第二个transpose变为（28，28），在最后一个conv2D 后，应为Stride默认是1，所以保持Size不变为（28，28）
***    
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/85571c60-834c-4c81-b948-ec3e204d0a51)
  

这里写一下，通过简单的事例来说明什么是GAN。我们有了法定的正版人民币样本币，首先要做的就是指定一家三方验钞机研发企业去研发验钞机，保证能最大程度的检验出假币和真币。那么即使这个验钞机技术或算法或精度肯定有误差，那么验钞机研发企业能保证做到最精确的地步，那么这个验钞机我们就认为是鉴定真币的唯一标准。 之后我们找一个副厂的造币企业去生产真币（其实是高精度假币）（但是这个副产其实也是我们指定的生产真币的合法造币企业，它生产出来的就应该是合法的真币），那么开始时候大多数生产的副产真币会被验钞机指明为假币，那么这个副产就会更新其生真币的质量，让法定验钞机检验为真币才行。那么就固定验钞机的性能参数，去提升副产的生产精度，那么经过训练之后，副产的“真币”，就会让验钞机也认为是真币的时候，其实我们就让副产（以假乱真），成为了真正的合格的造币厂了。他们做出来的“假币”其实和真币也就能达到一模一样了。  

***

### 8 - 从头编写训练循环
***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/b63ce4bb-dbb2-409f-b85f-46ca065ead9c)
  
这里是卷积操作，满足公式  Ho = (Hi - K + 2P)/S + 1. 这里的GlobalMaxPooling2D 是对每个（7，7，1）的图片取最大像素值，因为上一层是（None，7，7，128）,经过MaxPooling后就变为了（None，128）.    
从这个模型来看，输入是（28，28，1），输出前的一层是（128），最后一层是将 128 -> 1 进行判别。 可以看出我们可以将28*28的图片进行latent_dim到128. 这也是GAN生成器的输入维度。

***  
### 9 - keras中的循环神经网络（RNN）
***  


***

### 10 - Keras 中的遮盖和填充  
***









  

















  