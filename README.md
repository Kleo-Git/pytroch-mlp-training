## Configurable PyTorch Training Pipeline.

### Project Overview:
This project implements a small neural network in PyTorch to practice building and organising a configurable DL training pipeline, features include :
+ Configurable MLP architecture supporting arbitrary hidden-layer configurations.
+ Custom MSE, MAE and Huber loss implementations.
+ Configurable training loop using SGD.
+ Train and validation loss tracking and visualisation.
+ Custom early stopping class.
+ Model checkpointing and restoration.

### Limitations and future improvements:
+ Relies on synthetically generated datasets.
+ Supports limited regression losses and optimisers.
+ Does not currently implement reproducibility such as with random seed configuration.
+ Currently uses full-batch rather than mini-batch training.

### Installation and Usage:
git clone <https://github.com/Kleo-Git/pytroch-mlp-training>
cd pytorch-mlp-training
pip install -r requirements.txt

Run the script:
python mlp.py
    

