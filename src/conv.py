from activation import ReLU
from neuron import Neuron
from matrix_math import MatrixMath



# c'est quoi une couche de convolution ? 
# on passe des filters de taille kernel_size, 


class Conv2d :
    def __init__(self, filters, kernel_size, activation=ReLU, stride=1) :
        self.filters = filters
        self.kernel_size = kernel_size
        self.activation=activation
        self.stride=stride
        

        
        return