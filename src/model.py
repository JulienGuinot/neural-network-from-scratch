import random
import json

from src.cost import CrossEntropy 
from src.optimize import SGD
from src.layers import Dense


class Model: 
    def __init__(self, layers=[None]) : 
        self.layers = layers
        self.dense_layers = []
        
        for layer in self.layers :
            if isinstance(layer, Dense) : 
                self.dense_layers.append(layer)
                
                
                
                
        # Check basique pour s'assurer que la structure du modèle est cohérente 
        # J'avais mis Dense(2, 8) -> Dense(2, 8) par erreur et ca a log une erreur 
        # pas claire                
        for i in range(len(self.dense_layers)-1): 
            first = self.dense_layers[i]
            next = self.dense_layers[i+1]
            if first.neuron_count != next.input_size :
                print(f"Erreur : la couche {first} envoie {first.neuron_count} valeurs, alors que {next} en attends {next.input_size} ")
        
        self.loss = CrossEntropy()
        self.optimizer = SGD()
        
    def forward(self, probs) : 
        for layer in self.layers : 
            probs = layer.forward(probs)

        return probs
    
    
    def backward(self, probs, target) : 
        grad = self.loss.backward(probs, target)
        
        for layer in reversed(self.layers[:-1]) :
            grad = layer.backward(grad) 
        return grad 
    
    
    
    
    def train(self, x, y, epochs, batch_size=32, shuffle=False, status_every = 10): 
        print("Starting training...")
            
        index = list(range(len(x)))
        
        for epoch in range(epochs) : 
            
            if (shuffle) :
                random.shuffle(index)
            
            
            losses=[]
            for start in range(0, len(x), batch_size) :
                batch = index[start: start + batch_size ]
                
                for i in batch : 
                    probs = self.forward(x[i])
                    losses.append(self.loss.forward(probs, y[i]))
                    
                    
                    self.backward(probs, y[i])
                    
                    
                self.optimizer.step(self.dense_layers, batch_size)
                [layer.zero_grad() for layer in self.dense_layers]
          
            if epoch %status_every == 0: 
                print(f"Epoch {epoch} completed, loss : {sum(losses)/len(x)}")
        self.training_complete = True
    
    
    
    
    def info(self) : 
        params = 0
        for layer in self.dense_layers : 
            params += (layer.input_size * layer.neuron_count)
        
        print("Params : ", params)


    # On peut surement reprendre la logique de cost.py
    # Mais je veux voir si j'arrive à le faire marcher comme ac
     
    def test(self, x_test, y_test) :
        
        self.score = []
        if not self.training_complete : 
            return "Training has not been done yet"
    
        for i in range(len(x_test)) :
            preds = self.predict(x_test[i])
            max_pred = preds.index(max(preds))
            
            
            print("Max pred : ", max_pred, "Actual result : ",y_test[i])
            if round(max_pred) == y_test[i] :
                self.score.append(1)
            else: self.score.append(0)
            
            
        return sum(self.score)  / len(x_test)
    
    
    def save(self, out_path="out/weights.json") :
        data = {"layers": []}

        
        for layer in self.layers:
            layer_data = {"type": type(layer).__name__}

            if isinstance(layer, Dense):
                layer_data.update({
                    "input_size": layer.input_size,
                    "neuron_count": layer.neuron_count,
                    "neurons": [
                        {"weights": neuron.weights, "bias": neuron.bias}
                        for neuron in layer.neurons
                    ],
                })

            data["layers"].append(layer_data)
        
        

        with open("data.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
                
        
            

    
    def predict(self, input) : 
        return self.forward(input)
    