from dataclasses import dataclass

from src.nn import MLP
from src.engine import Value


@dataclass
class Dataset:
    inputs: list[list[float | int]]
    targets: list[float | int] | None = None

    def __post_init__(self):
        if self.targets is not None:
            assert len(self.inputs) == len(self.targets)


def mean_square_error(expected: list, actual: list) -> Value:
    assert len(expected) == len(actual)
    start = Value(0.0)
    cum_errors = sum(((pred - out) ** 2 for pred, out in zip(expected, actual)), start)
    return cum_errors / len(expected)


def train(
    mlp: MLP,
    train_set: Dataset,
    alpha: float = 0.01,
    epochs: int = 10,
    error_fn = mean_square_error,
):
    # one output neuron
    assert len(mlp.layers[-1].neurons) == 1
    for epoch in range(epochs):
        predictions = []
        for example in train_set.inputs:
            pred = mlp(example)
            predictions.append(pred[0])

        loss = error_fn(train_set.targets, predictions)

        mlp.zero_grad()
        loss.backward()

        for param in mlp.parameters():
            param.data -= alpha * param.gradient

        print(f"Epoch {epoch}: Loss {loss.data}")


def predict(mlp: MLP, dataset: Dataset):
    predictions = []
    for example in dataset.inputs:
        pred = mlp(example)
        predictions.append(pred[0])
    return predictions
