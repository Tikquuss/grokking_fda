import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import inspect

class Power(nn.Module):
    def __init__(self, power=2):
        super().__init__()
        self.power = power

    def forward(self, x):
        return torch.pow(x, self.power)

    def __repr__(self):
        # Get the arguments passed to the __init__ method
        init_params = inspect.signature(self.__init__).parameters
        # Get the values of these parameters from the instance
        init_args = {name: getattr(self, name, None) for name in init_params if name != 'self'}
        # Print them in the desired format
        formatted_params = ', '.join(f'{name}={value}' for name, value in init_args.items())
        return f'Power({formatted_params})'


class PowerReLU(nn.Module):
    """
    Activation function f(x) = (max(0, x))^power
    Inspired by the paper [Primer: Searching for Efficient Transformers for Language Modeling](https://arxiv.org/pdf/2109.08668)
    """
    def __init__(self, power=2):
        super().__init__()
        self.power = power

    def forward(self, x):
        return torch.pow(F.relu(x), self.power)

    def __repr__(self):
        # Get the arguments passed to the __init__ method
        init_params = inspect.signature(self.__init__).parameters
        # Get the values of these parameters from the instance
        init_args = {name: getattr(self, name, None) for name in init_params if name != 'self'}
        # Print them in the desired format
        formatted_params = ', '.join(f'{name}={value}' for name, value in init_args.items())
        return f'PowerReLU({formatted_params})'

class Swish(nn.Module):
    def __init__(self, beta=1.0):
        super(Swish, self).__init__()
        self.beta = torch.nn.Parameter(torch.tensor(data=beta, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        return x * torch.sigmoid(x * self.beta)

    def __repr__(self):
        # Get the arguments passed to the __init__ method
        init_params = inspect.signature(self.__init__).parameters
        # Get the values of these parameters from the instance
        init_args = {name: getattr(self, name, None) for name in init_params if name != 'self'}
        # Print them in the desired format
        formatted_params = ', '.join(f'{name}={value}' for name, value in init_args.items())
        return f'Swish({formatted_params})'

def get_activation_class(f):
    """get_activation_class(torch.tanh) for to get the tanh activation"""
    class Activation(nn.Module):
        def forward(self, x):
            return f(x)
        def __str__(self):
            return f"Activation with {f.__str__()}"
        def __repr__(self):
            return f"Activation({f.__str__()})"
    return Activation

class nnArcTanh(nn.Module):
    def forward(self, x):
        """ x in (-1, 1) +/- 1e-7"""
        return torch.arctanh(x)

class nnArcSigmoid(nn.Module):
    def forward(self, x):
        """x in (0, 1)"""
        return torch.log(x / (1-x))

class nnSin(nn.Module):
    def forward(self, x):
        return torch.sin(x)

class nnArcSin(nn.Module):
    def forward(self, x):
        """x in (-1, 1)"""
        return torch.arcsin(x)