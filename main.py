from src.model import Model
from src.dataloader import load_mnist
from src.activation import ReLU, Softmax
from src.layers import Dense


X_train, y_train = load_mnist(kind='train')
X_test, y_test = load_mnist( kind='t10k')


X_train = [x / 255 for x in X_train[0:200]]
y_train = y_train[0:200]
X_test = X_test[0:25]
y_test = y_test[0:25]

print(X_train[0])

model = Model([
    Dense(784, 128),
    ReLU(),
    Dense(128, 64),
    ReLU(),
    Dense(64, 10), # on a 10 classes donc la dernière layer doit avoir 10 neurones
    Softmax()
])




model.train(
    x=X_train,
    y=y_train,
    epochs=10,
    batch_size=32,
    shuffle=True,
    status_every=1
)






print(model.predict(X_test[0]), y_test[0])



