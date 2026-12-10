## Neural net from scratch (python & random) : no numpy


# Why do this ?

I did a course on deep learning a while ago and learned to use tensorflow as in tf_example.py.

I really liked using it as it was super easy to make models work and predict things correctly, but 
It did not help me in grasping a clear understanding of the underlying mechanisms that power Deep Learning.

Ok so apparrently if you put it data + training time suddently predictions work ? seemed kind of magic.

I had heard of backpropagation, learning rates, optimizers etc, but  tensorflow makes them so easy
to implement that for me it did not click. How does the optimizer "know" which weight to update and 
in which direction, by how many etc.

Also, with tensorflow, it looked like the layers communicated between each other naturally,
and it was unclear how the layers pass info, either forward or backward. 



In order to understand better, I challenged myself to re-create tensorflow abstractions in pure python, 
so I could get the knowledge I was missing. 


