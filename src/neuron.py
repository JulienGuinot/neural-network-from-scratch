from src.utils import CustomRandom
random = CustomRandom()



'''
Neuron class, based on :
Output = ϕ(∑ (xi ⋅ wi) + b)
'''
class Neuron : 
    def __init__(self, input_size, bias=0) :
        self.weights = random.randn(input_size)
        self.bias = bias
        self.zero_grad()
        
    def zero_grad(self) :
        self.grad_weights = [0.0] * len(self.weights)
        self.grad_bias = 0.


    def forward(self, inputs) :
        self.inputs = inputs
        
        
        # Chaque neurone a autants de weights qu'il recoit d'inputs
        # forward calcule juste la somme des produits de chaque input avec chaque weight correspondant.
        # A cette somme de prduits, qui est la valeur du neurone, on ajoute le biais. puis on retourne la
        # valeur du neurone pourla couche suivant qui va la recevoir. 
        
        
        # Mais en vrai, au lieu de loop sur tout, on peut juste faire matmul(inputs x self.weights) ?

        self.value = sum(
            x * w
            for x, w in zip(inputs, self.weights)
        )
        
        self.value += self.bias

        return self.value


    def backward(self, grad):

        # On calcule la responsabilité de chaque weight dans la production de la reponse finale
        # Le grad weight est pas utilisé tout de suite ca sera le role de l'optimiseur
        # pour chaque weight du neurone, on fera alors : weight[i] -= ((learning_rate * grad_weights[i]) / batch_size)
        for i, x in enumerate(self.inputs) : 
            self.grad_weights[i] += x * grad


        # on ajuste le grad bias
        # ca sera utilisé plus tard par l'optimiseur pour mettre à jour le biais
        # du neurone comme ceci : bias -= ((learning_rate * grad_bias) / batch_size)
        self.grad_bias += grad

        # On retourne les gradients pour la layer précédente
        # en déterminant l'importance qu'a eu chaque poids 
        # dans la production de la réponse
        return [grad * w for w in self.weights]

