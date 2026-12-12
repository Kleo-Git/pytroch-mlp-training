def calc_model_params(model):

    biases = 0
    weights = 0
    params = 0

    for param in model.parameters():

        if param.dim() == 1:
            biases += param.shape[0]
        elif param.dim() == 2:
            weights += param.shape[0]*param.shape[1]
    params = biases + weights

    return params

def manual_model_params_calc(in_dim, hidden_layers, out_dim):
    biases = sum(hidden_layers) + out_dim

    if len(hidden_layers) > 0:
        weights = in_dim * hidden_layers[0]
        for i in range(len(hidden_layers)-1):
            weights += hidden_layers[i]*hidden_layers[i+1]
        weights += out_dim * hidden_layers[-1]
    else:
        weights = in_dim * out_dim

    return weights+biases