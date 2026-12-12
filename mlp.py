import torch
import copy
import inspect
import matplotlib.pyplot as plt
from early_stopping import EarlyStopping
from loss_functions import regression_loss
from paramcounters import calc_model_params, manual_model_params_calc
from data_helpers import generate_data, split_data, test_function, test_function2, test_function3
from dataclasses import dataclass

class MyModel(torch.nn.Module):

    def __init__(self, input_size=2, hidden_layers = None, output_size=2):

        super().__init__()

        if hidden_layers is None:
            hidden_layers = []

        self.activation = torch.nn.ReLU()
        self.layers = torch.nn.ModuleList()

        if len(hidden_layers) == 0:
            self.layers.append(torch.nn.Linear(input_size, output_size))

        else:
            self.layers.append(torch.nn.Linear(input_size, hidden_layers[0]))

            for i in range(len(hidden_layers)-1):
                self.layers.append(torch.nn.Linear(hidden_layers[i], hidden_layers[i+1]))

            self.layers.append(torch.nn.Linear(hidden_layers[-1], output_size))

    def forward(self, x):

        last_index = len(self.layers)-1

        for i, layer in enumerate(self.layers):
            x = layer(x)

            if (i < last_index):
                x = self.activation(x)

        return x

def plot_graph(data, loss_type):
    if len(data) > 0:
        plt.xlabel("Epochs")
        plt.ylabel(f"{loss_type} log scale")
        plt.yscale("log")
        plt.plot(data)

@dataclass
class TrainingConfig:
    num_samples : int = 1000
    num_epochs : int = 100
    patience : int = 2
    learning_rate : float = 0.1
    train_split_percent : float = 0.75
    log_interval : int = 0
    loss_type : str = "mse"
    plot_losses : bool = False

def training_loop(model, func, config : TrainingConfig):
    input_data, output_data = generate_data(func, config.num_samples)
    inp_train, out_train, inp_val, out_val = split_data(input_data, output_data, train_pct = config.train_split_percent)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)

    early_stopper = EarlyStopping(early_stopping=config.patience)

    train_loss_curve=[]
    val_loss_curve=[]

    for e in range(config.num_epochs):

        optimizer.zero_grad()
        model_preds = model(inp_train)
        train_loss = regression_loss(model_preds, out_train, loss_type=config.loss_type)

        with torch.no_grad():
            model_val_preds = model(inp_val)
            val_loss = regression_loss(model_val_preds, out_val, loss_type=config.loss_type)

        if config.log_interval > 0:
            if (e+1) % config.log_interval == 0:
                print(f"Train Loss = {train_loss}, Val Loss = {val_loss}, epoch {e+1} out of {config.num_epochs}")

        train_loss_curve.append(train_loss.detach().item())
        val_loss_curve.append(val_loss.detach().item())

        if early_stopper.check_stop(val_loss, model=model, optimizer=optimizer):
            print(f"Validation loss not improved for {config.patience} epochs, stopping training")
            break   

        train_loss.backward()
        optimizer.step()

    if early_stopper.best_weights is not None:
        model.load_state_dict(early_stopper.best_weights)
    if early_stopper.optimizer_state is not None:
        optimizer.load_state_dict(early_stopper.optimizer_state)

    if config.plot_losses:
        plot_graph(train_loss_curve, loss_type=config.loss_type)
        plot_graph(val_loss_curve, loss_type=config.loss_type)
        plt.show()
    return model, train_loss_curve, val_loss_curve

if __name__ == "__main__":
    #Defining models
    learner_model = MyModel(2, [32,32,32], 1)
    config = TrainingConfig(
        num_samples = 1000,
        num_epochs = 500,
        patience = 5,
        learning_rate = 0.1,
        train_split_percent = 0.75,
        log_interval = 0,
        loss_type = "mse",
        plot_losses = True,
        )

    model, train_loss, val_loss = training_loop(learner_model, test_function, config)
    
