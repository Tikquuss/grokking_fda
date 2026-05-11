# 
import torch
from torch import optim

import re
import inspect

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from optimizers.sag import SimpleSAG, SAGBase, SAGWithd
from optimizers.sgd import CustomSGD, SAGSGDBase, SAGSGDWithd
from optimizers.adam import CustomAdam, \
    SAGAdamSimpleBase, SAGAdamBase, \
    SAGAdamSimpleWithd, SAGAdamWithd, \
    AdamCosineWithWarmup, AdamInverseSqrtWithWarmup

########################################################################################
########################################################################################

class CombinedOptimizer:
    def __init__(self, optimizers):
        """
        Initializes the CombinedOptimizer with a list of optimizers.

        Args:
            optimizers (list): List of optimizer objects.
        """
        self.optimizers = optimizers

    def zero_grad(self):
        """
        Sets the gradients of all optimized tensors to zero by calling `zero_grad` on each optimizer.
        """
        for optimizer in self.optimizers:
            optimizer.zero_grad()

    def step(self, closure=None):
        """
        Performs a single optimization step for each optimizer.

        Args:
            closure (callable, optional): A closure that reevaluates the model and returns the loss.
        """
        for optimizer in self.optimizers:
            optimizer.step(closure=closure)

    def add_param_group(self, param_group):
        """
        Adds a parameter group to all optimizers in the list.

        Args:
            param_group (dict): Parameter group to add.
        """
        for optimizer in self.optimizers:
            optimizer.add_param_group(param_group)

    def __repr__(self):
        s = "\n " + "\n ".join([str(optimizer) for optimizer in self.optimizers])
        return f'CombinedOptimizer({s})'

########################################################################################
########################################################################################

class NoamOpt:
    "Optim wrapper that implements rate."

    def __init__(self, model_size, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        self._rate = 0

    def step(self):
        "Update parameters and rate"
        self._step += 1
        rate = self.rate()
        for p in self.optimizer.param_groups:
            p['lr'] = rate
        self._rate = rate
        self.optimizer.step()

    def rate(self, step=None):
        "Implement `lrate` above"
        if step is None:
            step = self._step
        return self.factor * \
               (self.model_size ** (-0.5) *
                min(step ** (-0.5), step * self.warmup ** (-1.5)))

    def zero_grad(self):
        self.optimizer.zero_grad()

########################################################################################
########################################################################################

def get_all_optims(
        learning_rate:float, weight_decay=0.0, momentum=0.9, beta1=0.9, beta2=0.99,
        max_iter=20,history_size=100, line_search_fn='None',
    ):
    learning_rate=str(learning_rate)
    weight_decay=str(weight_decay)
    momentum=str(momentum)
    beta1=str(beta1)
    beta2=str(beta2)

    max_iter=str(max_iter)
    history_size=str(history_size)
    line_search_fn=str(line_search_fn)

    all_optims = {
        "sgd" : f"sgd,lr={learning_rate},momentum=0,dampening=0,weight_decay={weight_decay},nesterov=False",
        "momentum" : f"sgd,lr={learning_rate},momentum={momentum},dampening=0.9,weight_decay={weight_decay},nesterov=False",
        "nesterov" : f"sgd,lr={learning_rate},momentum={momentum},dampening=0,weight_decay={weight_decay},nesterov=True",
        "asgd" : f"asgd,lr={learning_rate},lambd=0.0001,alpha=0.75,t0=1000000.0,weight_decay={weight_decay}",
        "rmsprop" : f"rmsprop,lr={learning_rate},alpha=0.99,weight_decay={weight_decay},momentum=0,centered=False",
        "rmsprop_mom" : f"rmsprop,lr={learning_rate},alpha=0.99,weight_decay={weight_decay},momentum={momentum},centered=False",
        "rprop" : f"rprop,lr={learning_rate},etaplus=0.5,etaminus=1.2,step_min=1e-06,step_max=50",
        "adadelta" : f"adadelta,lr={learning_rate},rho=0.9,weight_decay={weight_decay}", 
        "adagrad" : f"adagrad,lr={learning_rate},lr_decay=0,weight_decay={weight_decay},initial_accumulator_value=0", 
        "adam" : f"adam,lr={learning_rate},weight_decay={weight_decay},beta1={beta1},beta2={beta2},amsgrad=False",
        "adamw" : f"adamw,lr={learning_rate},weight_decay={weight_decay},beta1={beta1},beta2={beta2},amsgrad=False",
        "amsgrad" : f"adam,lr={learning_rate},weight_decay={weight_decay},beta1={beta1},beta2={beta2},amsgrad=True",
        "adamax" : f"adamax,lr={learning_rate},weight_decay={weight_decay},beta1={beta1},beta2={beta2}",
        "custom_adam" : f"custom_adam,lr={learning_rate},weight_decay={weight_decay},beta1={beta1},beta2={beta2}",
        "adam_inverse_sqrt" : f"adam_inverse_sqrt,lr={learning_rate},weight_decay={weight_decay},beta1={beta1},beta2={beta2},warmup_updates=4000,warmup_init_lr=1e-7,exp_factor=0.5",
        "adam_cosine" : f"adam_cosine,lr={learning_rate},weight_decay={weight_decay},beta1={beta1},beta2={beta2},warmup_updates=4000,warmup_init_lr=1e-7,min_lr=1e-9,init_period=1000000,period_mult=1,lr_shrink=0.75",
        "lbfgs" : f"lbfgs,lr={learning_rate},max_iter={max_iter},max_eval=None,tolerance_grad=1e-07,tolerance_change=1e-09,history_size={history_size},line_search_fn={line_search_fn}",
    }
    return all_optims

########################################################################################
########################################################################################

def get_optimizer_str(
        optimizer_name:str, learning_rate:float, weight_decay=0.0, momentum=0.9, beta1=0.9, beta2=0.99,
        max_iter=20,history_size=100, line_search_fn='None'
    ):
    optimizer_str = get_all_optims(
        learning_rate, weight_decay, momentum, beta1, beta2, 
        max_iter, history_size, line_search_fn
    )[optimizer_name]
    return optimizer_str

########################################################################################
########################################################################################
    
def get_params_from_string(s : str, separator = ",", have_method=True):
    re_float="^[+-]?(\d+(\.\d*)?|\.\d+)$"
    # https://stackoverflow.com/a/41668652/11814682
    re_scient="[+\-]?[^A-Za-z]?(?:0|[1-9]\d*)(?:\.\d*)?(?:[eE][+\-]?\d+)"
    if "," in s:
        if have_method :
            method = s[:s.find(separator)]
            s = s[s.find(separator) + 1:]
        else :
            method = ""
        optim_params = {}
        for x in s.split(separator):
            split = x.split('=')
            assert len(split) == 2
            try:
                float(split[1])
                assert (re.match(re_float, split[1]) is not None) or (re.match(re_scient, split[1]) is not None)
                optim_params[split[0]] = float(split[1])
            except ValueError:
                optim_params[split[0]] = split[1]
    else:
        method = s
        optim_params = {}
        
    return method, optim_params

########################################################################################
########################################################################################

def bool_flag(s):
    """
    Parse boolean arguments from the command line.
    """
    FALSY_STRINGS = {'off', 'false', '0'}
    TRUTHY_STRINGS = {'on', 'true', '1'}
    if s.lower() in FALSY_STRINGS:
        return False
    elif s.lower() in TRUTHY_STRINGS:
        return True
    else:
        raise TypeError("Invalid value for a boolean flag!")

########################################################################################
########################################################################################

def get_optimizer_params(s):
    """
    Parse optimizer parameters.
    Input should be of the form:
        - "sgd,lr=0.001"
        - "adagrad,lr=0.001,lr_decay=0.05"
    noamopt : Optim wrapper that implements rate.
        -"factor_ae=1,warmup_ae=200"
    """

    s = s.replace(" ", "") # remove spaces
    method, optim_params = get_params_from_string(s, separator = ",", have_method=True)
    #al = "sgd","asgd","rmsprop","rprop","adadelta","adagrad","adam","adamax","custom_adam","adam_inverse_sqrt","adam_cosine","sag"
    #al = "sgd","asgd","rmsprop","rprop","adadelta","adagrad","adam","adamax","sag"
    if method == 'sgd':
        # https://pytorch.org/docs/stable/generated/torch.optim.SGD.html
        #"lr=,momentum=0,dampening=0,weight_decay=0,nesterov=False"
        optim_params["nesterov"] = bool_flag(optim_params.get("nesterov", 'False'))
        optim_fn = optim.SGD
        #optim_fn = CustomSGD
        assert 'lr' in optim_params
    elif method == 'asgd':
        # https://pytorch.org/docs/stable/generated/torch.optim.ASGD.html
        # https://sci-hub.se/10.1137/0330046
        # https://www.quora.com/How-does-Averaged-Stochastic-Gradient-Decent-ASGD-work
        # lr=,lambd=0.0001,alpha=0.75,t0=1000000.0,weight_decay=0
        optim_fn = optim.ASGD
    elif method == 'rmsprop':
        # https://pytorch.org/docs/stable/generated/torch.optim.RMSprop.html
        #lr=,alpha=0.99,weight_decay=0,momentum=0,centered=False
        optim_params["centered"] = bool_flag(optim_params.get("centered", 'False'))
        optim_fn = optim.RMSprop
    elif method == 'rprop':
        # https://pytorch.org/docs/stable/generated/torch.optim.Rprop.html
        # lr=,etas=(0.5, 1.2), step_sizes=(1e-06, 50)
        # lr=,etaplus=0.5,etaminus=1.2,step_min=1e-06,step_max=50
        optim_params['etas'] = (optim_params.pop('etaplus', 0.5), optim_params.pop('etaminus', 1.2))
        optim_params['step_sizes'] = (optim_params.pop('step_min', 1e-06), optim_params.pop('step_max', 50))
        optim_fn = optim.Rprop
    elif method == 'adadelta':
        # https://pytorch.org/docs/stable/generated/torch.optim.Adadelta.html
        # lr=,rho=0.9,weight_decay=0
        optim_fn = optim.Adadelta
    elif method == 'adagrad':
        # https://pytorch.org/docs/stable/generated/torch.optim.Adagrad.html
        # lr=,lr_decay=0,weight_decay=0,initial_accumulator_value=0
        optim_fn = optim.Adagrad
    elif method in ['adam', 'adamw', 'adamax', 'custom_adam', 'adam_inverse_sqrt', 'adam_cosine']:
        # lr, betas,weight decay,amsgrad
        optim_params['betas'] = (optim_params.pop('beta1', 0.9), optim_params.pop('beta2', 0.999))
        if method in ['adam', 'adamw'] :
            # lr=0.001,betas=(0.9,0.999),eps=1e-08,weight_decay=0,amsgrad=False 
            optim_params["amsgrad"] = bool_flag(optim_params.get("amsgrad", 'False'))
            optim_fn = optim.Adam if method == 'adam' else optim.AdamW
        elif method == 'adamax':
            # https://pytorch.org/docs/stable/generated/torch.optim.Adamax.html
            # lr=0.002,betas=(0.9,0.999),eps=1e-08,weight_decay=0
            optim_fn = optim.Adamax
        elif method == 'custom_adam' :
            # lr=,betas=(0.9,0.999),eps=1e-8,weight_decay=0
            optim_fn = CustomAdam 
        elif method == 'adam_inverse_sqrt':
            # lr=,betas=(0.9,0.999),eps=1e-8,weight_decay=0,warmup_updates=4000,warmup_init_lr=1e-7,exp_factor=0.5
            optim_fn = AdamInverseSqrtWithWarmup
        elif method == 'adam_cosine':
            # lr=,betas=(0.9, 0.999),eps=1e-8,weight_decay=0,warmup_updates=4000,warmup_init_lr=1e-7,min_lr=1e-9,init_period=1000000,period_mult=1,lr_shrink=0.75
            optim_fn = AdamCosineWithWarmup
    elif 'lbfgs' in method.lower() :
        # https://pytorch.org/docs/stable/generated/torch.optim.LBFGS.html
        # lr=1,max_iter=20,max_eval=None,tolerance_grad=1e-07,tolerance_change=1e-09,history_size=100,line_search_fn=None
        optim_fn = optim.LBFGS
    elif "sag" in method :
        if method == 'sagbase':
            optim_fn = SAGBase
        else :
            assert 'batch_mode' in optim_params
            assert 'init_y_i' in optim_params
            optim_params["batch_mode"] = bool_flag(optim_params["batch_mode"])
            optim_params["init_y_i"] = bool_flag(optim_params["init_y_i"])
            optim_params["sum_all"] = bool_flag(optim_params.get("sum_all", 'False'))
            with_d = bool_flag(optim_params.pop("with_d", 'True'))
            if method == 'sag' : 
                # good without decay
                # SAGWithd is slightly better than SAGBase
                optim_fn = SAGWithd if with_d else SAGBase 
            elif method == 'sag_sgd' :
                optim_params["nesterov"] = bool_flag(optim_params.get("nesterov", 'False'))
                # good without decay
                # SAGSGDWithd is slightly better than SAGSGDBase
                optim_fn =  SAGSGDWithd if with_d else SAGSGDBase
            elif method == 'sag_adam' :
                optim_params['betas'] = (optim_params.pop('beta1', 0.9), optim_params.pop('beta2', 0.999))
                #optim_params['weight_decay'] = 1.0 
                if with_d :
                    optim_fn = SAGAdamSimpleWithd # good, but unstable
                    #optim_fn = SAGAdamWithd # good, but unstable
                else :
                    optim_fn = SAGAdamSimpleBase # good
                    #optim_fn = SAGAdamBase # bad
    else:
        raise Exception('Unknown optimization method: "%s"' % method)

    return method, optim_params, optim_fn


########################################################################################
########################################################################################

def get_optimizer(parameters, s, noamopt=""):
    """
    Parse optimizer parameters.
    Input should be of the form:
        - "sgd,lr=0.001"
        - "adagrad,lr=0.001,lr_decay=0.05"
    noamopt : Optim wrapper that implements rate.
        -"factor_ae=1,warmup_ae=200"
    """
    method, optim_params, optim_fn = get_optimizer_params(s)

    # check that we give good parameters to the optimizer
    # inspect.getargspec() is deprecated since Python 3.0, use inspect.signature() or inspect.getfullargspec()
    try : 
        #expected_args = inspect.getargspec(optim_fn.__init__)[0]
        expected_args = inspect.getfullargspec(optim_fn.__init__)[0]
    except (ValueError, AttributeError): 
        #Function has keyword-only parameters or annotations, use getfullargspec() API which can support them
        #AttributeError: module 'inspect' has no attribute 'getargspec'
        
        #expected_args = inspect.getfullargspec(optim_fn.__init__)[0]
        expected_args = inspect.getargspec(optim_fn.__init__)[0]

    assert expected_args[:2] == ['self', 'params']
    if not all(k in expected_args[2:] for k in optim_params.keys()):
        raise Exception('Unexpected parameters: expected "%s", got "%s"' % (
            str(expected_args[2:]), str(optim_params.keys())))

    if noamopt != "" :
        _, params = get_params_from_string(s=noamopt, have_method=False)
        return NoamOpt(params["d_model"], params["factor_ae"], params["warmup_ae"], optim_fn(parameters, **optim_params))
    else :
        return optim_fn(parameters, **optim_params)

########################################################################################
########################################################################################

# class DummyScheduler():
#     """
#     Dummy LR Scheduler
#     """
#     def __init__(self, optimizer, *args, **kwargs):
#         super().__init__()
    
#     def step(self, *args, **kwargs):
#         pass


class DummyScheduler:
    """
    Dummy LR Scheduler that supports standard methods like state_dict, load_state_dict, etc.,
    but does nothing to the optimizer or learning rates.
    """
    def __init__(self, optimizer, *args, **kwargs):
        """
        Initialize the DummyScheduler.

        Args:
            optimizer (Optimizer): Wrapped optimizer (required to match the API, not used).
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.
        """
        self.optimizer = optimizer
        self._state = {}

    def step(self, *args, **kwargs):
        """
        Dummy step function that does nothing.

        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.
        """
        pass

    def state_dict(self):
        """
        Return the state of the scheduler as a dictionary.

        Returns:
            dict: A dictionary representing the scheduler's state.
        """
        return self._state

    def load_state_dict(self, state_dict):
        """
        Load the scheduler's state from a dictionary.

        Args:
            state_dict (dict): The state dictionary to load.
        """
        self._state.update(state_dict)

    def get_last_lr(self):
        """
        Get the last computed learning rate(s).

        Returns:
            list: A list of the last learning rates.
        """
        return [group['lr'] for group in self.optimizer.param_groups]

########################################################################################

def get_lr_scheduler(optimizer, s) :
    """
    Parse lr_scheduler parameters.
    Input should be of the form:
        - "reduce_lr_on_plateau,factor=0.2,patience=20,min_lr=0.00005,mode=min,monitor=val_loss"

    """
    if (not s) or (s in ["none", None, False]) :
        s = ""

    s = s.replace(" ", "") # remove spaces
    method, scheduler_params = get_params_from_string(s, separator = ",", have_method=True)
    monitor = scheduler_params.pop("monitor", "val_loss")
    method = method.lower()
    if (not method) or (method in ["none", None, False]) :
        # scheduler_str="none"
        scheduler_fn=DummyScheduler
    elif method == "reduce_lr_on_plateau" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html#torch.optim.lr_scheduler.ReduceLROnPlateau
        # Reduce learning rate when a metric has stopped improving.
        # scheduler_str="reduce_lr_on_plateau,mode=min,factor=0.1,patience=10,threshold=0.0001,threshold_mode=rel,cooldown=0,min_lr=0,eps=1e-08"
        scheduler_fn=optim.lr_scheduler.ReduceLROnPlateau
    elif method == "constant_lr" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ConstantLR.html#torch.optim.lr_scheduler.ConstantLR
        # Decays the learning rate of each parameter group by a small constant factor until the number of epoch reaches a pre-defined milestone: total_iters.
        # scheduler_str="constant_lr,factor=0.3333333333333333,total_iters=5,last_epoch=-1"
        scheduler_fn=optim.lr_scheduler.ConstantLR
    elif method == "linear_lr" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LinearLR.html#torch.optim.lr_scheduler.LinearLR
        # Decays the learning rate of each parameter group by linearly changing small multiplicative factor until the number of epoch reaches a pre-defined milestone: total_iters.
        # scheduler_str="linear_lr,start_factor=0.3333333333333333,end_factor=1.0,total_iters=5,last_epoch=-1"
        scheduler_fn=optim.lr_scheduler.LinearLR
    elif method == "cosine_annealing_lr" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html#torch.optim.lr_scheduler.CosineAnnealingLR
        # Set the learning rate of each parameter group using a cosine annealing schedule, where η_max is set to the initial lr and T_{cur} is the number of epochs since the last restart in SGDR
        #scheduler_str="cosine_annealing_lr,T_max=TODO,eta_min=0,last_epoch=-1"
        scheduler_fn=optim.lr_scheduler.CosineAnnealingLR
    elif method == "exponential_lr" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ExponentialLR.html#torch.optim.lr_scheduler.ExponentialLR
        # Decays the learning rate of each parameter group by gamma every epoch.
        # scheduler_str="exponential_lr,gamma=TODO,last_epoch=-1"
        scheduler_fn=optim.lr_scheduler.ExponentialLR
    elif method == "lambda_lr" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html#torch.optim.lr_scheduler.LambdaLR
        # Sets the learning rate of each parameter group to the initial lr times a given function.
        # scheduler_str="lambda_lr,lr_lambda=TODO,last_epoch=-1"
        scheduler_fn=optim.lr_scheduler.LambdaLR
    elif method == "multiplicative_lr" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.MultiplicativeLR.html#torch.optim.lr_scheduler.MultiplicativeLR
        # Multiply the learning rate of each parameter group by the factor given in the specified function.
        # scheduler_str="multiplicative_lr,lr_lambda=TODO,last_epoch=-1"
        scheduler_fn=optim.lr_scheduler.MultiplicativeLR
    elif method == "step_lr" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.StepLR.html#torch.optim.lr_scheduler.StepLR
        # Decays the learning rate of each parameter group by gamma every step_size epochs.
        # scheduler_str="step_lr,step_size=TODO,gamma=0.1,last_epoch=-1"
        scheduler_fn=optim.lr_scheduler.StepLR
    elif method == "multi_step_lr" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.MultiStepLR.html#torch.optim.lr_scheduler.MultiStepLR
        # Decays the learning rate of each parameter group by gamma once the number of epoch reaches one of the milestones.
        # scheduler_str="milestones=TODO,gamma=0.1,last_epoch=-1"
        scheduler_fn=optim.lr_scheduler.MultiStepLR
    elif method == "cyclic_lr" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CyclicLR.html#torch.optim.lr_scheduler.CyclicLR
        # Sets the learning rate of each parameter group according to cyclical learning rate policy (CLR).
        # scheduler_str="cyclic_lr,base_lr=TODO,max_lr=TODO,step_size_up=2000,step_size_down=None,mode='triangular',gamma=1.0,scale_fn=None,scale_mode=cycle,cycle_momentum=True,base_momentum=0.8,max_momentum=0.9,last_epoch=-1"
        scheduler_fn=optim.lr_scheduler.CyclicLR
    elif method == "one_cycle_lr" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.OneCycleLR.html#torch.optim.lr_scheduler.OneCycleLR
        # Sets the learning rate of each parameter group according to the 1cycle learning rate policy.
        # scheduler_str="one_cycle_lr,max_lr=TODO,total_steps=None,epochs=None,steps_per_epoch=None,pct_start=0.3,anneal_strategy=cos,cycle_momentum=True,base_momentum=0.85,max_momentum=0.95,div_factor=25.0,final_div_factor=10000.0,three_phase=False,last_epoch=-1"
        scheduler_fn = optim.lr_scheduler.OneCycleLR
    elif method == "cosine_annealing_warm_restarts" :
        # https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingWarmRestarts.html#torch.optim.lr_scheduler.CosineAnnealingWarmRestarts
        # Set the learning rate of each parameter group using a cosine annealing schedule, where η_max is set to the initial lr, T_cur is the number of epochs since the last restart and 
        # T_i is the number of epochs between two warm restarts in SGDR
        # scheduler_str="T_0=TODO,T_mult=1,eta_min=0,last_epoch=-1"
        scheduler_fn=optim.lr_scheduler.CosineAnnealingWarmRestarts
    # elif method == "chained_scheduler" :
    #     # Chains list of learning rate schedulers.
    #     scheduler_fn = optim.lr_scheduler.ChainedScheduler
    # elif method == "sequential_lr" :
    #     # Receives the list of schedulers that is expected to be called sequentially during optimization process and milestone points that provides exact intervals to reflect which scheduler is supposed to be called at a given epoch.
    #     scheduler_fn = optim.lr_scheduler.SequentialLR
    else:
        raise Exception('Unknown lr scheduler method: "%s"' % method)

    # check that we give good parameters to the optimizer
    try : 
        expected_args = inspect.getargspec(scheduler_fn.__init__)[0]
    except (ValueError, AttributeError) : 
        #Function has keyword-only parameters or annotations, use getfullargspec() API which can support them
        #AttributeError: module 'inspect' has no attribute 'getargspec'
        expected_args = inspect.getfullargspec(scheduler_fn.__init__)[0]
    assert expected_args[:2] == ['self', 'optimizer']
    if not all(k in expected_args[2:] for k in scheduler_params.keys()):
        raise Exception('Unexpected parameters: expected "%s", got "%s"' % (
            str(expected_args[2:]), str(scheduler_params.keys())))

    return scheduler_fn(optimizer, **scheduler_params), monitor

########################################################################################
########################################################################################

def configure_optimizers_from_dic(parameters_dic, s_optim_dic, s_lr_scheduler=None):

    all_methods = []
    for _, v in s_optim_dic.items():
        s = v.replace(" ", "") # remove spaces
        method, _ = get_params_from_string(s, separator = ",", have_method=True)
        all_methods.append(method)

    if len(set(all_methods)) == 1 :
        parameters = []
        for key in parameters_dic.keys():
            params = {'params': parameters_dic[key]}
            ##
            s = s_optim_dic[key]
            method, optim_params, optim_fn = get_optimizer_params(s)
            for k, v in optim_params.items() :
                params[k] = v
            ##
            parameters.append(params)
        ###
        optimizer = get_optimizer(parameters, s)
    else :
        optimizers = [get_optimizer(parameters_dic[key], s_optim_dic[key]) for key in parameters_dic.keys()]
        optimizer = CombinedOptimizer(optimizers)

    scheduler, monitor = get_lr_scheduler(optimizer, s_lr_scheduler)
    return optimizer, scheduler, monitor

########################################################################################
########################################################################################

def configure_optimizers_from_list(parameters_list, s_optim_list, s_lr_scheduler=None):

    all_methods = []
    for v in s_optim_list :
        s = v.replace(" ", "") # remove spaces
        print(s)
        method, _ = get_params_from_string(s, separator = ",", have_method=True)
        all_methods.append(method)

    if len(set(all_methods)) == 1 :
        parameters = []
        for p, s in zip(parameters_list, s_optim_list):
            params = {'params': p}
            ##
            method, optim_params, optim_fn = get_optimizer_params(s)
            for k, v in optim_params.items() :
                params[k] = v
            ##
            parameters.append(params)
        ###
        optimizer = get_optimizer(parameters, s)
    else :
        optimizers = [get_optimizer(parameters, s) for parameters, s in zip(parameters_list, s_optim_list)]
        optimizer = CombinedOptimizer(optimizers)

    scheduler, monitor = get_lr_scheduler(optimizer, s_lr_scheduler)
    return optimizer, scheduler, monitor

########################################################################################
########################################################################################

def configure_optimizers(parameters, s_optim, s_lr_scheduler=None):
    if type(parameters) == dict :
        return configure_optimizers_from_dic(parameters, s_optim, s_lr_scheduler)
    elif type(parameters) == list :
        print("parameters is a ===========================")
        return configure_optimizers_from_list(parameters, s_optim, s_lr_scheduler)

    optimizer = get_optimizer(parameters, s_optim)    
    scheduler, monitor = get_lr_scheduler(optimizer, s_lr_scheduler)
    return optimizer, scheduler, monitor

########################################################################################
########################################################################################

if __name__ == "__main__":
    

    learning_rate = 1e-3
    weight_decay = 1e-2
    optimizer_name = "sgd"
    optimizer_name = "momentum"
    optimizer_name = "adamw"
    #optimizer_name = 'lbfgs'
    optimizer_str = get_optimizer_str(
        optimizer_name, learning_rate, weight_decay, momentum=0.9, beta1=0.9, beta2=0.99,
        max_iter=20, history_size=100, line_search_fn='strong_wolfe'
    )

    optimizer_str="adamw,lr=0.001,weight_decay=0.00001"
    print(optimizer_str)

    model = torch.nn.Linear(2, 2)
    optimizer, scheduler, monitor = configure_optimizers(model.parameters(), optimizer_str, s_lr_scheduler="")
    # print(optimizer, scheduler, monitor)

    # scheduler_str = "reduce_lr_on_plateau,factor=0.2,patience=20,min_lr=0.00005,mode=min,monitor=val_loss"
    # print(scheduler_str)

    # model_1 = torch.nn.Linear(2, 2)
    # model_2 = torch.nn.Linear(2, 2)
    
    # # parameters = [{'params':model_1.parameters(), 'lr':learning_rate}, {'params':model_2.parameters(), 'lr':10, 'weight_decay':100}]
    # # optimizer, scheduler, monitor = configure_optimizers(parameters, optimizer_str, s_lr_scheduler=scheduler_str)
    # # print(optimizer, scheduler, monitor)
    
    # parameters_dic = {"model_1":model_1.parameters(), "model_2":model_2.parameters()}
    # optimizer_str_1 = get_optimizer_str("momentum", learning_rate, weight_decay, momentum=0.1, beta1=0.1, beta2=0.3)
    # optimizer_str_2 = get_optimizer_str("adam", learning_rate/10, weight_decay*10, momentum=0.9, beta1=0.9, beta2=0.99)
    # optimizer_str = {"model_1":optimizer_str_1, "model_2":optimizer_str_2}
    # optimizer, scheduler, monitor = configure_optimizers_from_dic(parameters_dic, optimizer_str, s_lr_scheduler="")
    # print(optimizer, scheduler, monitor)

    