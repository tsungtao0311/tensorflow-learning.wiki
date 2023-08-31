# 核心基础知识Wiki  
## 一、随机梯度下降  
### 1、梯度下降  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/55832f5a-f768-4149-9137-bc5ddf82048c)
  
从此图我们详细的区分和理解一下导数、偏微分和梯度的概念。 
我们首先看理解一下函数  z=f(x,y)=x**2 + y** + b 这个三维的图形，z是x,y的函数，z是函数本身由x,y基于某种计算逻辑组成。    
导数简单理解就是函数 z 或 f(x,y) 在某个 x_y 坐标系中任意一点上在某个（delta(x), delta(y)）方向上的变化率。记住导数是Scalar标量，某点在任意方向上都可以有导数（这个导数就是方向导数）  
偏微分：其实就是方向导数的特例，在特定坐标轴上的方向导数，比如x轴，y轴上的方向导数就是偏微分。也是Scalar标量  
梯度：是带有方向的方向导数，是一个矢量。它就是（z对x偏微分，zd对y偏微分）这个向量。简单理解，梯度的大小就是函数z的值在（delta(x),delta(y)）这个坐标系方向上z的变化率大小。梯度的方向就是（z对x偏微分，zd对y偏微分）单位向量的方向。  

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/fb4bbadd-6676-48d6-a33c-8316050f6486)
  
以上是Sigmoid激活函数。它本身有个十分有利于反向传播的特性，就是如下特性  
  
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/617b3c56-6e1d-4885-8c7c-dd52e2b270d4)
  
也就是，我们如果计算了激活函数的值，我们就已经知道了其导数的值了。方便快捷。

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/f1d19d85-7eea-418a-87c5-76d8a573f024)
  
如上图，一般情况下我们会采用 sigmoid + MSE 来计算多分类问题，但是这组计算很容易出现梯度离散的情况。如果出现了梯度离散的情况，参数更新很慢甚至原地不动的情况，我们可以尝试采用Softmax + Crossentrophy 的方法来计算。 具体采用何种组合，还是要在实践中积累经验，不能一概而论。

***
![image](https://github.com/tsungtao0311/tensorflow-learning/assets/60370988/b8511866-e78f-495f-83ab-2af141370035)
  
如上图，如果给的预测结果(即crossentropy的第二个参数logits)是没有经过softmax处理的结果的，我们就需要在参数中给出from_logits= true,  如果我们的预测结果已经做过softmax处理了，那么参数from_logits就要给false才行。  一般情况，我们不提前单独做softmax, 直接把一般结果丢给crossentropy中，并给出参数from_logits=true就可以了。

***
