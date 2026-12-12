import torch

#Create MSE, MAE and Huber Loss loss functions
def regression_loss(model_estimate, true_value, huber_threshold = 1.0, loss_type="mse"):

    if model_estimate.shape != true_value.shape:
        raise ValueError("Error, model estimates and output value shapes don't match!")

    huber_aliases = {"huber", "huber_loss", "huber loss"}

    #MSE loss calculation
    if loss_type.lower() == "mse":
        loss = torch.mean((model_estimate - true_value)**2)

    #MAE loss calculation
    elif loss_type.lower() == "mae":
        loss = torch.mean(torch.abs(model_estimate - true_value))

    #Huber loss calculation
    elif loss_type.lower() in huber_aliases:
        if huber_threshold <= 0:
            print("Non-positive threshold, what are you trying to pull here? Setting huber_threshold = 1.0")
            huber_threshold = 1.0

        pred_difference = (model_estimate - true_value)
        loss = torch.mean(torch.where(torch.abs(pred_difference) <= huber_threshold, 
                                    0.5 * pred_difference**2,
                                    huber_threshold * (torch.abs(pred_difference) - 0.5 * huber_threshold)))

    else:
        raise ValueError("That is not a supported regression loss type, try mse, mae or huber loss!")

    return loss