import torch
import torch.nn as nn
import torch.nn.functional as F

import math

from typing import List, Dict, Tuple, Set, Optional, Union, Any, Callable

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.mlp import make_mlp, Feed_Forward_Neural_Network, initialize_weights

###########################################
################ CNN ######################
###########################################

class CNN(Feed_Forward_Neural_Network):
    def __init__(self):
        super().__init__()

    def initialize_weights(cls, init_params, widths, readout, fc=None, type_init='normal', init_scale=None, last_layer_zero_init=False, seed=None):
        """
        Initialize the weights of each trainable layer of your network using Normal or Kaming/Xavier uniform initialization.
        """
        assert type_init in ['kaiming', 'xavier', 'normal']

        if seed is not None:
            # Save the current random state
            torch_state = torch.get_rng_state()
            torch.manual_seed(seed)

        # Init the conv
        if init_params:
            with torch.no_grad():
                for layer in cls.conv :
                    if isinstance(layer, nn.Conv2d):
                        if type_init=="normal":
                            torch.nn.init.normal_(layer.weight, mean=0.0, std=1.0 / math.sqrt(layer.weight.shape[0]))
                            # torch.nn.init.normal_(layer.weight, mean=0.0, std=0.25**0.5 / np.power(2*layer.weight.shape[0], 1/3))
                        elif type_init=="kaiming":
                            nn.init.kaiming_uniform_(layer.weight)
                        elif type_init=="xavier":
                            nn.init.xavier_uniform_(layer.weight)
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)
        
        # Initialize 
        initialize_weights(cls, init_params, widths, readout, fc, type_init, init_scale, last_layer_zero_init, seed=None)

        # Restore the previous random state
        if seed is not None:
            torch.set_rng_state(torch_state)

    def get_representation(self, x) :
        """
        x : (batch size, input_dim*)
        input_dim : (C, H, W)
        """
        hidden = self.conv(x) # (batch_size, rep_dim*)
        return self.alpha * self.readout(hidden) # (batch_size, rep_dim*)

    def get_logits(self, representation) :
        """
        representation : (batch_size, rep_dim*)
        """
        return self.beta * self.fc(representation) # (batch_size, output_dim*)

    def get_activations(self, x) :
        """
        Return the activations of each layer of the network
        x : (batch_size, input_dim*)
        """

        layer_names = {id(layer): name for name, layer in self.named_modules()}
        activations = {}

        # Conv
        for layer in self.conv:
            x = layer(x)  # (batch_size, _*)
            activations[layer_names[id(layer)]] = x

        # Readout
        if len(self.widths) > 2:
            for layer in self.readout:
                x = layer(x)  # (batch_size, _*)
                activations[layer_names[id(layer)]] = x
            # Multiply the output of readout by alpha
            activations[layer_names[id(layer)]] = self.alpha * x  # (batch_size, rep_dim*)

        # FC
        x = self.beta * self.fc(x)  # (batch_size, output_dim*)
        activations[layer_names[id(self.fc)]] = x

        return activations

###########################################
################ Tiny CNN ################
###########################################

class TinyCNN(CNN):
    """
    2-layer CNN with width parameter k
    """
    def __init__(
        self, C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
        widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
        init_scale:float=None, init_params:bool=False, type_init:str="normal", last_layer_zero_init:bool=False, seed:int=None,
        alpha:float=1.0, beta:float=1.0):
        super().__init__()
        
        #assert H>=8 and W>=8, "Make sure H>=8 and H>=8"
        assert H>=2 and W>=2, "Make sure H>=2 and H>=2"
        k_C = int(k*C)

        self.conv = nn.Sequential(
            # Layer 1
            nn.Conv2d(in_channels=C, out_channels=k_C, kernel_size=3, stride=1, padding=1, dilation=1), # (kC, (H+2p-(ks-1)-1)/s + 1, ...) = (kC, H, W)
            nn.BatchNorm2d(k_C), # (kC, H, W)
            nn.ReLU(), # (kC, H, W)
            nn.MaxPool2d(kernel_size=2, stride=2), # (kC, (H+2p-(ks-1)-1)/s + 1, ...) = (kC, H/2, W/2)

            # Layer 2
            #nn.MaxPool2d(kernel_size=4, stride=4), # (kC, H/2*4, W/2*4) = (kC, H/8, W/8)
            nn.Flatten(start_dim=1, end_dim=-1), # kC x ... x ...
            nn.Dropout(p=dropout),
        )

        #hidden_dim = k_C * int(H/8) * int(W/8)
        hidden_dim = k_C * int(H/2) * int(W/2)

        widths = [hidden_dim] + widths_readout + [output_dim]
        self.widths = widths
        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_readout, bias=bias_readout, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_readout()] if activation_readout is not None else []))
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
                
        self.alpha=alpha
        self.beta=beta

        self.initialize_weights(init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)


###########################################
################ Small CNN ################
###########################################

class SmallCNN(CNN):
    """
    3-layer CNN with width parameter k
    """
    def __init__(
        self, C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
        widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
        init_scale:float=None, init_params:bool=False, type_init:str="normal", last_layer_zero_init:bool=False, seed:int=None,
        alpha:float=1.0, beta:float=1.0):
        super().__init__()

        #assert H>=16 and W>=16, "Make sure H>=16 and H>=16"
        assert H>=4 and W>=4, "Make sure H>=16 and H>=16"
        k_C = int(k*C)

        self.conv = nn.Sequential(
            # Layer 1
            nn.Conv2d(in_channels=C, out_channels=k_C, kernel_size=3, stride=1, padding=1, dilation=1), # (kC, (H+2p-(ks-1)-1)/s + 1, ...) = (kC, H, W)
            nn.BatchNorm2d(k_C), # (kC, H, W)
            nn.ReLU(), # (kC, H, W)
            nn.MaxPool2d(kernel_size=2, stride=2), # (kC, (H+2p-(ks-1)-1)/s + 1, ...) = (kC, H/2, W/2)

            # Layer 2
            nn.Conv2d(in_channels=k_C, out_channels=2*k_C, kernel_size=3, stride=1, padding=1, dilation=1), # (2kC, H/2, W/2)
            nn.BatchNorm2d(2*k_C), # (2kC, H/2, W/2)
            nn.ReLU(), # (2kC, H/2, W/2)
            nn.MaxPool2d(kernel_size=2, stride=2), # (2kC, H/4, W/4)

            # Layer 3
            #nn.MaxPool2d(kernel_size=4, stride=4), # (2kC, H/4*4, W/4*4) = (2kC, H/16, W/16)
            nn.Flatten(start_dim=1, end_dim=-1), # 2kC x ... x ...
            nn.Dropout(p=dropout),
        )

        #hidden_dim = 2*k_C * int(H/16) * int(W/16)
        hidden_dim = 2*k_C * int(H/4) * int(W/4)

        widths = [hidden_dim] + widths_readout + [output_dim]
        self.widths = widths

        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_readout, bias=bias_readout, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_readout()] if activation_readout is not None else []))
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
                
        self.alpha=alpha
        self.beta=beta

        self.initialize_weights(init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

#########################################
################ Medium CNN #############
#########################################

class MediumCNN(CNN):
    """
    5-layer CNN with width parameter k 
    Adapted from https://gitlab.com/harvard-machine-learning/double-descent/-/blob/master/models/mcnn.py
    """
    def __init__(
        self, C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
        widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
        init_scale:float=None, init_params:bool=False, type_init:str="normal",  last_layer_zero_init:bool=False, seed:int=None,
        alpha:float=1.0, beta:float=1.0):
        super().__init__()

        #assert H>=32 and W>=32, "Make sure H>=32 and W>=32"
        assert H>=8 and W>=8, "Make sure H>=8 and W>=8"
        k_C = int(k*C)

        self.conv = nn.Sequential(
            # Layer 1
            nn.Conv2d(C, k_C, kernel_size=3, stride=1, padding=1, bias=True), # (kC, (H+2*p-(ks-1)-1)/s + 1, ...) = (kC, H, W)
            nn.BatchNorm2d(k_C), # (kC, H, W)
            nn.ReLU(), # (kC, H, W)

            # Layer 2
            nn.Conv2d(k_C, 2*k_C, kernel_size=3, stride=1, padding=1, bias=True), # (2kC, (H+2*p-(ks-1)-1)/s + 1, ...) = (2kC, H, W)
            nn.BatchNorm2d(2*k_C), # (2kC, H, W)
            nn.ReLU(), # (2kC, H, W)
            nn.MaxPool2d(kernel_size=2, stride=2), # (2kC, (H+2*p-(ks-1)-1)/s + 1, ...) = (2kC, H/2, W/2)

            # Layer 3
            nn.Conv2d(2*k_C, 4*k_C, kernel_size=3, stride=1, padding=1, bias=True), # (4kC, (H/2+2*p-(ks-1)-1)/s + 1, ...) = (4kC, H/2, W/2)
            nn.BatchNorm2d(4*k_C), # (4kC, H/2, W/2)
            nn.ReLU(), # (4kC, H/2, W/2)
            nn.MaxPool2d(kernel_size=2, stride=2), # (4kC, (H+2*p-(ks-1)-1)/s + 1, ...) = (4kC, H/4, W/4)

            # Layer 4
            nn.Conv2d(4*k_C, 8*k_C, kernel_size=3, stride=1, padding=1, bias=True), # (4kC, H/4, W/4)
            nn.BatchNorm2d(8*k_C), # (8kC, H/4, W/4)
            nn.ReLU(), # (8kC, H/4, W/4)
            nn.MaxPool2d(kernel_size=2, stride=2), # (8kC, H/8, W/8)

            # Layer 5
            #nn.MaxPool2d(kernel_size=4, stride=4), # (8kC, H/8*4, W/8*4) = (8kC, H/32, W/32)
            nn.Flatten(start_dim=1, end_dim=-1), # 8kC x ... x ...
            nn.Dropout(p=dropout),
        )

        #hidden_dim = 8*k_C * int(H/32) * int(W/32)
        hidden_dim = 8*k_C * int(H/8) * int(W/8)

        widths = [hidden_dim] + widths_readout + [output_dim]
        self.widths = widths

        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_readout, bias=bias_readout, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_readout()] if activation_readout is not None else []))
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
                
        self.alpha=alpha
        self.beta=beta

        self.initialize_weights(init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

#########################################
################ Big CNN ################
#########################################

class BigCNN(CNN):
    """
    8-layer CNN with width parameter k 
    """
    def __init__(
        self, C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
        widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
        init_scale:float=None, init_params:bool=False, type_init:str="normal", last_layer_zero_init:bool=False, seed:int=None,
        alpha:float=1.0, beta:float=1.0):
        super().__init__()

        #assert H>=32 and W>=32, "Make sure H>=32 and W>=32"
        assert H>=16 and W>=16, "Make sure H>=16 and W>=16"
        k_C = int(k*C)
        
        self.conv = nn.Sequential(
            ## Layer 1
            nn.Conv2d(in_channels=C, out_channels=k_C, kernel_size=3, stride=1, padding=1, bias=True), # (kC, H, W)
            nn.BatchNorm2d(num_features=k_C), # (kC, H, W)
            nn.ReLU(), # (kC, H, W)

            # Layer 2
            nn.Conv2d(in_channels=k_C, out_channels=k_C, kernel_size=3, stride=1, padding=1, bias=True), # (kC, H, W)
            nn.BatchNorm2d(num_features=k_C), # (kC, H, W)
            nn.ReLU(), # (kC, H, W)
            nn.MaxPool2d(kernel_size=2, stride=2), # (kC, H/2, W/2)

            ## Layer 3
            nn.Conv2d(k_C, 2*k_C, kernel_size=3, stride=1, padding=1, bias=True), # (2kC, H/2, W/2)
            nn.BatchNorm2d(2*k_C), # (2kC, H/2, W/2)
            nn.ReLU(), # (2kC, H/2, W/2)

            # Layer 4
            nn.Conv2d(2*k_C, 2*k_C, kernel_size=3, stride=1, padding=1, bias=True), # (2kC, H/2, W/2)
            nn.BatchNorm2d(2*k_C), # (2kC, H/2, W/2)
            nn.ReLU(), # (2kC, H/2, W/2)
            nn.MaxPool2d(kernel_size=2, stride=2), # (2kC, H/4, W/4)

            ## Layer 5
            nn.Conv2d(2*k_C, 4*k_C, kernel_size=3, stride=1, padding=1, bias=True), # (4kC, H/4, W/4)
            nn.BatchNorm2d(4*k_C), # (4kC, H/4, W/4)
            nn.ReLU(), # (4kC, H/4, W/4)

            # Layer 6
            nn.Conv2d(4*k_C, 4*k_C, kernel_size=3, stride=1, padding=1, bias=True), # (4kC, H/4, W/4)
            nn.BatchNorm2d(4*k_C), # (4kC, H/4, W/4)
            nn.ReLU(), # (4kC, H/4, W/4)
            nn.MaxPool2d(kernel_size=2, stride=2), # (4kC, H/8, W/8)

            ## Layer 7
            nn.Conv2d(4*k_C, 8*k_C, kernel_size=3, stride=1, padding=1, bias=True), # (8kC, H/8, W/8)
            nn.BatchNorm2d(8*k_C), # (8kC, H/8, W/8)
            nn.ReLU(), # (8kC, H/8, W/8)
            nn.MaxPool2d(kernel_size=2, stride=2), # (8kC, H/16, W/16)

            # Layer 8
            #nn.MaxPool2d(kernel_size=2, stride=2), # (8kC, H/16*2, W/16*2) = (8kC, H/32, W/32)
            nn.Flatten(start_dim=1, end_dim=-1), # 8kC x ... x ...
            nn.Dropout(p=dropout),
        )

        #hidden_dim = 8*k_C * int(H/32) * int(W/32)
        hidden_dim = 8*k_C * int(H/16) * int(W/16)

        widths = [hidden_dim] + widths_readout + [output_dim]
        self.widths = widths

        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_readout, bias=bias_readout, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_readout()] if activation_readout is not None else []))
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
                
        self.alpha=alpha
        self.beta=beta

        self.initialize_weights(init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

#####################################
################ VGG ################
#####################################

cfg = {
    'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'VGG19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}

class VGG(CNN):
    """
    VGG 11, 13, 16 and 19
    Adapted from https://github.com/kuangliu/pytorch-cifar
    """
    def __init__(
        self, vgg_name:str, C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
        widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
        init_scale:float=None, init_params:bool=False, type_init:str="normal", last_layer_zero_init:bool=False, seed:int=None,
        alpha:float=1.0, beta:float=1.0):
        
        super(VGG, self).__init__()

        assert vgg_name in cfg.keys()
        
        assert H>=32 and W>=32, "Make sure H>=32 and W>=32"
        # TODO : use k and C
        # k_C = int(k*C)

        vgg_name = vgg_name.upper() # We want "VGG__" == "vgg__""
        self.conv = self._make_layers(C, cfg[vgg_name])
        
        # TODO : adapt 512 to (H, W)
        hidden_dim = 512
        widths = [hidden_dim] + widths_readout + [output_dim]
        self.widths = widths
        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_readout, bias=bias_readout, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_readout()] if activation_readout is not None else []))
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
                
        self.alpha=alpha
        self.beta=beta

        self.initialize_weights(init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

    def _make_layers(self, in_channels, cfg):
        layers = []
        for x in cfg:
            if x == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layers += [nn.Conv2d(in_channels, x, kernel_size=3, padding=1),
                           nn.BatchNorm2d(x),
                           nn.ReLU(inplace=True)]
                in_channels = x
        layers += [nn.AvgPool2d(kernel_size=1, stride=1), nn.Flatten(start_dim=1, end_dim=-1)]
        return nn.Sequential(*layers)
        
#####################################
################ ResNet #############
#####################################

# Adapted from https://github.com/kuangliu/pytorch-cifar

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(CNN):
    """
    Resnet
    k=21.34 and C=3 (k*C = 64) is standard ResNet
    """
    def __init__(
        self, block:nn.Module, num_blocks:List, C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
        widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
        init_scale:float=None, init_params:bool=False, type_init:str='normal', last_layer_zero_init:bool=False, seed:int=None,
        alpha:float=1.0, beta:float=1.0):

        super(ResNet, self).__init__()

        k_C = int(k*C)
        self.in_planes = k_C
        self.conv1 = nn.Conv2d(C, k_C, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(k_C) # TODO : remove?
        self.layer1 = self._make_layer(block, k_C, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 2*k_C, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 4*k_C, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 8*k_C, num_blocks[3], stride=2)

        self.conv = nn.Sequential()
        
        # TODO : adapt 8*k_C*block.expansion to (H, W)
        hidden_dim = 8*k_C*block.expansion
        widths = [hidden_dim] + widths_readout + [output_dim]
        self.widths = widths
        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_readout, bias=bias_readout, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_readout()] if activation_readout is not None else []))
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
                
        self.alpha=alpha
        self.beta=beta

        self.initialize_weights(init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def get_representation(self, x) :
        """
        x : (batch size, input_dim*)
        input_dim : (C, H, W)
        """
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out) # 512*4*4
        ###
        out = F.avg_pool2d(out, 4) # 
        out = out.view(out.size(0), -1)
        ###
        return self.alpha * self.readout(out) # (batch_size, rep_dim*)

    def get_logits(self, representation) :
        """
        representation : (batch_size, rep_dim*)
        """
        out = representation + 0
        ###
        #out = F.avg_pool2d(out, 4)
        #out = out.view(out.size(0), -1)
        ###
        logits = self.fc(out) # (batch size, n_class)
        return self.beta * logits

    def get_activations(self, x) :
        """
        Return the activations of each layer of the network
        x : (batch_size, input_dim*)
        """

        layer_names = {id(layer): name for name, layer in self.named_modules()}
        activations = {}

        out = F.relu(self.bn1(self.conv1(x)))
        activations[layer_names[id(self.conv1)]] = out
        out = self.layer1(out)
        activations[layer_names[id(self.layer1)]] = out
        out = self.layer2(out)
        activations[layer_names[id(self.layer2)]] = out
        out = self.layer3(out)
        activations[layer_names[id(self.layer3)]] = out
        out = self.layer4(out) # 512*4*4
        activations[layer_names[id(self.layer4)]] = out
        ###
        out = F.avg_pool2d(out, 4) # 
        out = out.view(out.size(0), -1)
        activations["avg_pool"] = out
        ###
        
        # Readout
        if len(self.widths) > 2:
            for layer in self.readout:
                out = layer(out)  # (batch_size, _*)
                activations[layer_names[id(layer)]] =  out
            # Multiply the output of readout by alpha
            activations[layer_names[id(layer)]] = self.alpha *  out  # (batch_size, rep_dim*)

        # # FC
        out = self.beta * self.fc(out)  # (batch_size, output_dim*)
        activations[layer_names[id(self.fc)]] = out

        return activations

def ResNet18(
    C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
    widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
    init_scale:float=None, init_params:bool=False, type_init:str='normal', last_layer_zero_init:bool=False, seed:int=None,
    alpha:float=1.0, beta:float=1.0):
    assert H>=25 and W>=25, "Make sure H>=25 and W>=25"
    return ResNet(
        BasicBlock, [2, 2, 2, 2], C, H, W, output_dim, k, dropout, 
        widths_readout, activation_readout, bias_readout, bias_classifier, 
        init_scale, init_params, type_init, last_layer_zero_init, seed, alpha, beta)

def ResNet34(
    C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
    widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
    init_scale:float=None, init_params:bool=False, type_init:str='normal', last_layer_zero_init:bool=False, seed:int=None,
    alpha:float=1.0, beta:float=1.0):
    assert H>=25 and W>=25, "Make sure H>=25 and W>=25"
    return ResNet(
        BasicBlock, [3, 4, 6, 3], C, H, W, output_dim, k, dropout, 
        widths_readout, activation_readout, bias_readout, bias_classifier, 
        init_scale, init_params, type_init, last_layer_zero_init, seed, alpha, beta)

def ResNet50(
    C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
    widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
    init_scale:float=None, init_params:bool=False, type_init:str='normal', last_layer_zero_init:bool=False, seed:int=None,
    alpha:float=1.0, beta:float=1.0):
    assert H>=25 and W>=25, "Make sure H>=25 and W>=25"
    return ResNet(
        Bottleneck, [3, 4, 6, 3], C, H, W, output_dim, k, dropout, 
        widths_readout, activation_readout, bias_readout, bias_classifier, 
        init_scale, init_params, type_init, last_layer_zero_init, seed, alpha, beta)

def ResNet101(
    C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
    widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
    init_scale:float=None, init_params:bool=False, type_init:str='normal', last_layer_zero_init:bool=False, seed:int=None,
    alpha:float=1.0, beta:float=1.0):
    assert H>=25 and W>=25, "Make sure H>=25 and W>=25"
    return ResNet(
        Bottleneck, [3, 4, 23, 3], C, H, W, output_dim, k, dropout, 
        widths_readout, activation_readout, bias_readout, bias_classifier, 
        init_scale, init_params, type_init, last_layer_zero_init, seed, alpha, beta)

def ResNet152(
    C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
    widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
    init_scale:float=None, init_params:bool=False, type_init:str='normal', last_layer_zero_init:bool=False, seed:int=None,
    alpha:float=1.0, beta:float=1.0):
    assert H>=25 and W>=25, "Make sure H>=25 and W>=25"
    return ResNet(
        Bottleneck, [3, 8, 36, 3], C, H, W, output_dim, k, dropout, 
        widths_readout, activation_readout, bias_readout, bias_classifier, 
        init_scale, init_params, type_init, last_layer_zero_init, seed, alpha, beta)

def get_resnet(
    resnet_name:str, C:int, H:int, W:int, output_dim:int, k:float=21.34, dropout:float=0.0, 
    widths_readout:List=[], activation_readout:Callable=None, bias_readout:bool=True, bias_classifier:bool=True, 
    init_scale:float=None, init_params:bool=False, type_init:str='normal', last_layer_zero_init:bool=False, seed:int=None,
    alpha:float=1.0, beta:float=1.0):
    return {
        'resnet18' : ResNet18,
        'resnet34' : ResNet34,
        'resnet50' : ResNet50,
        'resnet101' : ResNet101,
        'resnet152' : ResNet152,
    }[resnet_name](
        C, H, W, output_dim, k, dropout, 
        widths_readout, activation_readout, bias_readout, bias_classifier, 
        init_scale, init_params, type_init, last_layer_zero_init, seed, alpha, beta)

if __name__ == "__main__":

    C = 1
    H = W = 32
    k = 21
    n_classes = 10

    bias_classifier=True
    widths_readout=[] 
    activation_readout=nn.ReLU
    activation_readout=nn.Identity
    bias_readout=True

    #model = TinyCNN(
    #model = SmallCNN(
    #model = MediumCNN(
    #model = BigCNN(
    #model = VGG("VGG11",
    model = get_resnet('resnet18',
        C, H, W, output_dim=n_classes, k=k, dropout=0.0, 
        widths_readout=widths_readout, activation_readout=activation_readout, bias_readout=bias_readout, bias_classifier=bias_classifier, 
        init_scale=None, init_params=False, type_init='normal', last_layer_zero_init=False, seed=None, alpha=1.0, beta=1.0)
        
    print(model)

    x = torch.rand(2, C, H, W)
    print(x.shape)

    logits, h = model(x, activation=True)
    print(logits.shape, h.shape)

    activations = model.get_activations(x)
    print(activations.keys())
    # for k, v in activations.items():
    #     print(f"{k}: {v.shape}")