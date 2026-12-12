import torch
import copy
class EarlyStopping():

    def __init__(self, early_stopping = 2):
        self.patience = early_stopping
        self.best_loss = torch.inf
        self.stop_counter = 0
        self.best_weights = None
        self.optimizer_state = None

    def check_stop(self, loss, model, optimizer):
        scalar_loss = loss.item()

        if self.patience > 0:
            if scalar_loss < self.best_loss:
                #This creates a physical file to restore weights, whereas deepcopy keeps it in memory, suitable for small scale experimentation
                #torch.save(model.state_dict(), "best_weights")
                self.copy_weights(model)
                self.save_optimizer_state(optimizer)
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
        self.best_weights = copy.deepcopy(model.state_dict())

    def save_optimizer_state(self, optimizer):
        self.optimizer_state =  copy.deepcopy(optimizer.state_dict())