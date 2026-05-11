import inspect

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from optimizers.optim import get_params_from_string

class EarlyStoppingNone():
    def __init__(self):
        super(EarlyStoppingNone, self).__init__()
        self.monitor = "train_losses"

    def __call__(self, all_metrics):
        pass

    def step(self):
        return False

    def __repr__(self):
        return f''

class EarlyStopping(EarlyStoppingNone):
    def __init__(self, monitor:str, stopping_threshold:float, patience:int, mode:str='auto', min_delta:float=None):
        """
        monitor (str) : quantity to be monitored 
        stopping_threshold (float): Stops training immediately once the monitored quantity reaches this threshold. 
            It is useful when we know that going beyond a certain optimal value does not further benefit us.
        patience (int) : number of validation epochs with no improvement after which training will be stopped. 
        mode (str) : one of {min, max, auto}. 
            In min mode, training will stop when the quantity monitored has stopped decreasing
            In max mode it will stop when the quantity monitored has stopped increasing; 
            in auto mode, the direction is automatically inferred from the name of the monitored quantity.
        min_delta (float) : minimum change in the monitored quantity to qualify as an improvement, 
            i.e. an absolute change of less than min_delta, will count as no improvement.

        Examples :
            early_stopping = EarlyStopping(monitor='val_acc', stopping_threshold=1., patience=100)
            early_stopping = EarlyStopping(monitor='train_loss', stopping_threshold=0., patience=100)
            early_stopping = EarlyStopping(monitor='grad_norm', stopping_threshold=0., patience=1, mode="min")
        """
        super(EarlyStopping, self).__init__()

        self.monitor = monitor
        self.stopping_threshold = stopping_threshold
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta

        common_monitor = {
            "train_loss" : ["train", "loss"],
            "test_loss" : ["test", "loss"],
            "val_loss" : ["test", "loss"],
            "train_accuracy" : ["train", "accuracy"],
            "test_accuracy" : ["test", "accuracy"],
            "val_accuracy" : ["test", "accuracy"]
            }
        if monitor in common_monitor.keys() :
            if mode not in ['min', 'max'] : self.mode = 'min' if 'loss' in monitor else 'max'
            self.monitor = common_monitor[monitor]
        else :
            assert mode in ['min', 'max']
        
        self.current_value = 0
        self.previous_value = 0
        self.tol_step = 0

    def __call__(self, all_metrics):
        """
        """
        if type(self.monitor) == list :
            value = all_metrics[self.monitor[0]][self.monitor[1]][-1]
        else :
            value = all_metrics[self.monitor][-1]

        self.previous_value = self.current_value + 0
        self.current_value = value + 0
        if self.min_delta is not None :
            delta = self.current_value - self.previous_value
            cond = self.mode == 'max' and self.current_value - self.previous_value <= self.min_delta
            cond |= self.mode == 'min' and self.previous_value - self.current_value <= self.min_delta
        else :
            cond = self.mode == 'max' and self.current_value >= self.stopping_threshold
            cond |= self.mode == 'min' and self.current_value <= self.stopping_threshold

        if cond : self.tol_step+=1
        else : self.tol_step=0

    def step(self):
        return self.tol_step>=self.patience
        #if self.tol_step>=self.patience : break

    def __repr__(self):
        # Get the arguments passed to the __init__ method
        init_params = inspect.signature(self.__init__).parameters
        # Get the values of these parameters from the instance
        init_args = {name: getattr(self, name, None) for name in init_params if name != 'self'}
        # Print them in the desired format
        formatted_params = ', '.join(f'{name}={value}' for name, value in init_args.items())
        return f'EarlyStopping({formatted_params})'

def get_early_stopping(early_stopping_str:str=''):
    """
    early_stopping_str = "monitor=val_acc,stopping_threshold=1.0,patience=100"
    early_stopping_str = "monitor=val_loss,stopping_threshold=0.0,patience=100"
    """
    if early_stopping_str :
        _, early_stopping_params = get_params_from_string(early_stopping_str, separator=",", have_method=False)
        return EarlyStopping(**early_stopping_params)
    else :
        return EarlyStoppingNone()