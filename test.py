import torch
import copy
from mlp import MyModel

def test_function(x1, x2):
    return torch.sin(x1) + 0.5*(x2**2)

def test_function2(x1, x2, x3, x4):
    return torch.stack((x1+x2, x3+x4), dim=-1)

def test_function3(x1, x2):
    return torch.stack((x1+x2, x1-x2), dim=-1)

def test_function4(x1, x2):
    return x1+x2

class EarlyStopping():

    def __init__(self, early_stopping = 2):
        self.patience = early_stopping
        self.best_loss = torch.inf
        self.stop_counter = 0
        self.best_weights = None

    def check_stop(self, loss, model):
        scalar_loss = loss.item()
        
        if self.patience > 0:
            if scalar_loss < self.best_loss:
                #This creates a physical file to restore weights, whereas deepcopy keeps it in memory, suitable for small scale experimentation
                #torch.save(model.state_dict(), "best_weights")
                self.copy_weights(model)
                self.best_loss = scalar_loss
                self.stop_counter = 0
            else:
                self.stop_counter += 1

            if self.stop_counter >= self.patience:
                return True
            else:
                return False
        else:
            return False

    def copy_weights(self, model):
        self.best_weights = copy.deepcopy(model)

if __name__ == "__main__":
    model = MyModel(3, [3], output_size=3)
    print(model.layers[0].weight)
    a = EarlyStopping()
    print(a.best_weights)




