from torch import nn


# Step 1: Define the reusable MLP model.
class BookingModel(nn.Module):

    # Step 2: Accept the input feature count and hidden layer sizes.
    def __init__(self, input_size, hidden_layers):
        super().__init__()

        layers = []
        previous_size = input_size

        # Step 3: Construct the hidden layers with ReLU activations.
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(previous_size, hidden_size))
            layers.append(nn.ReLU())

            previous_size = hidden_size

        # Step 4: Construct the output layer with one neuron.
        layers.append(nn.Linear(previous_size, 1))

        self.network = nn.Sequential(*layers)

    # Step 5: Define the forward pass.
    def forward(self, x):
        return self.network(x).squeeze(-1)