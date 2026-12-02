#| Entrée   | Classe |
#| -------- | ------ |
#| `[0, 0]` | 0      |
#| `[0, 1]` | 1      |
#| `[1, 0]` | 1      |
#| `[1, 1]` | 0      |
#
#- [ ] Réseau : `Dense(2, 8) -> ReLU -> Dense(8, 2) -> Softmax`
#- [ ] Boucle : forward, coût, backward (couches en ordre inverse), `step`, `zero_grad`
#- [ ] Afficher le coût moyen toutes les 100 epochs
#- [ ] Le coût tend vers 0 et les 4 prédictions sont justes
#
# Si le coût stagne, le problème vient presque toujours de l'étape 3.



from src.model import Model
from src.layers import Dense
from src.activation import ReLU, Softmax




inputs = [
    [[0, 0, 0], 0],
    [[0, 0, 1], 1],
    [[0, 1, 0], 1],
    [[0, 1, 1], 0],
    [[1, 0, 0], 1],
    [[1, 0, 1], 0],
    [[1, 1, 0], 0],
    [[1, 1, 1], 1],
]



model = Model([
    Dense(3, 20),
    ReLU(),
    Dense(20, 2),
    Softmax()
])



model.train(
    x=[input[0] for input in inputs] ,
    y=[input[1] for input in inputs],
    epochs=1000,
    shuffle=True,
    status_every=100
)

print(model.predict([0,0, 1]), 1)



model.save()