import inspect
import torch

def generate_data(func, num_samples):
    in_dim = len(inspect.signature(func).parameters)

    input_data = torch.randn(num_samples, in_dim)

    cols = torch.unbind(input_data, dim=1)
    output_data = func(*cols)

    #Safety check in case functions return shape [N], instead of [N, 1]
    if len(output_data.shape) == 1:
        output_data.unsqueeze_(1)

    return input_data, output_data

def split_data(input_data, output_data, train_pct = 0.75):

    num_samples = input_data.shape[0]

    if train_pct >= 1 or train_pct <= 0:
            raise ValueError("Training split of total dataset must be between 0 and 1")

    train_samples = int(train_pct * num_samples)
    #val_samples = num_samples - train_samples

    inp_train = input_data[0 : train_samples]
    out_train = output_data[0 : train_samples]
    inp_val = input_data[train_samples : num_samples]
    out_val = output_data[train_samples : num_samples]

    return inp_train, out_train, inp_val, out_val


def test_function(x1, x2):
    return torch.sin(x1) + 0.1*(x2**2)

def test_function2(x1, x2, x3, x4):
    return torch.stack((x1+x2, x3+x4), dim=1)

def test_function3(x1, x2):
    return torch.stack((x1+x2, x1-x2, 2*x1), dim=-1)

if __name__ == "__main__":
    a, b = generate_data(test_function, 13)
    e, f, c, d = split_data(a, b)
