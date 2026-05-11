import torch
import re
import os
from tqdm import tqdm

# # Set the working directory to the parent directory of your top-level package
# import os, sys
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from plotters.utils import get_training_phases

STATE_NAME = 'model'
STATE_NAME = 'state'

########################################################################################
########################################################################################

# ## torch.save(model, f"{checkpoint_path}/{fileName}_{STATE_NAME}_{cur_step}.pth")
# MODEL_FILE_NAME_REGEX = rf'_{STATE_NAME}_[0-9]+.pth$'
# MODEL_FILE_NAME_REGEX_MATCH = rf'_{STATE_NAME}_([0-9]+).pth$'

# ## torch.save(model, f"{checkpoint_path}/{fileName}_{STATE_NAME}_{cur_step}_acc={test_acc}_loss={test_loss}.pth")
MODEL_FILE_NAME_REGEX = rf'_{STATE_NAME}_\d+_acc=[\d.eE+-]+_loss=[\d.eE+-]+\.pth$'
MODEL_FILE_NAME_REGEX_MATCH = rf'_{STATE_NAME}_(\d+)_acc=([\d.eE+-]+)_loss=([\d.eE+-]+)\.pth$'

# ## torch.save(model, f"{checkpoint_path}/{fileName}-step={cur_step}-test_acc={test_acc}-test_loss={test_loss}-train_acc={train_acc}-train_loss={train_loss}.pth")
# MODEL_FILE_NAME_REGEX = r'-step=\d+-test_acc=[\d.eE+-]+-test_loss=[\d.eE+-]+-train_acc=[\d.eE+-]+-train_loss=[\d.eE+-]+\.pth$'
# MODEL_FILE_NAME_REGEX_MATCH = r'-step=(\d+)-test_acc=([\d.eE+-]+)-test_loss=([\d.eE+-]+)-train_acc=([\d.eE+-]+)-train_loss=([\d.eE+-]+)\.pth$'   

########################################################################################
########################################################################################

def sorted_nicely(l): 
    """ Sort the given iterable in the way that humans expect.
    https://stackoverflow.com/a/2669120/11814682
    """ 
    convert = lambda text: int(text) if text.isdigit() else text 
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)] 
    return sorted(l, key = alphanum_key)

########################################################################################
########################################################################################

def get_step(f): return int(f.split(".pth")[0].split("_")[-1])

########################################################################################
########################################################################################

def extract_metrics(file_name, fileName=None, model_file_name_regex_match=MODEL_FILE_NAME_REGEX_MATCH):
    """ Extract step, accuracy, and loss from the file name """
    pattern = '^' + ('(.*)' if fileName is None else re.escape(fileName)) + model_file_name_regex_match
    match_info = re.match(pattern, file_name)
    if match_info :
        i = 2 if fileName is None else 1
        step = int(match_info.group(i))
        try :
            test_acc = float(match_info.group(i+1))
            test_loss = float(match_info.group(i+2))
            # train_acc = float(match.group(i+3))
            # train_loss = float(match.group(i+4))
            # return step, test_acc, test_loss, train_acc, train_loss
        except IndexError: #no such group
            test_acc = 0.0
            test_loss = 0.0
        return step, test_acc, test_loss

    return None, None, None
    # return None, None, None, None, None

########################################################################################
########################################################################################

def get_model_files(checkpoint_path, fileName=None, model_file_name_regex=MODEL_FILE_NAME_REGEX):
    pattern = f'^' + ('.*' if fileName is None else re.escape(fileName)) + model_file_name_regex
    model_files = [f for f in os.listdir(checkpoint_path) if os.path.isfile(os.path.join(checkpoint_path, f)) and  re.match(pattern, f)]
    model_files = sorted_nicely(model_files)
    return model_files

########################################################################################
########################################################################################

def filter_and_bestmodel(model_files, metrics_dict, selected_steps=None, best_metric="loss"):
    """
    metrics_dict = {file : (step, test_acc, test_loss, train_acc, train_loss)}
    """
    ## Find best statistics in general
    metrics = [(f, metrics_dict[f]) for f in model_files] # (f, (step, test_acc, test_loss, train_acc, train_loss))
    # Find the best model based on the specified metric

    # If the metrics  list is empty 
    # (1) and the model_files list is not empty, return the last model as best
    # (2) and the model_files list is empty, return empty string as best
    if len(metrics) == 0 :
        if len(model_files) == 0 : return [], [], ("", (0, 0.0, 0.0)), ("", (0, 0.0, 0.0))
        best_model_file_global = model_files[-1] # str
        best_model_info_global = metrics_dict[best_model_file_global] # (step, test_acc, test_loss, train_acc, train_loss)
        best_model_step_global = best_model_info_global[0] # int
        all_steps = [metrics_dict[f][0] for f in model_files] #####
        return model_files, all_steps, (best_model_file_global, best_model_info_global), (best_model_file_global, best_model_info_global)
    
    if best_metric == "accuracy":
        best_model_info = max(metrics, key=lambda x: x[1][1])  # x[1][1] is test_accuracy
    elif best_metric == "loss":
        best_model_info = min(metrics, key=lambda x: x[1][2])  # x[1][2] is test_loss

    else:
        raise ValueError("best_metric must be 'loss' or 'accuracy'")

    best_model_file_global = best_model_info[0] # str
    best_model_info_global = best_model_info[1] # (step, test_acc, test_loss, train_acc, train_loss)
    best_model_step_global = best_model_info_global[0] # int
    all_steps = [metrics_dict[f][0] for f in model_files] #####
    
    if selected_steps is None:
        return model_files, all_steps, (best_model_file_global, best_model_info_global), (best_model_file_global, best_model_info_global) 

    # Filter based on selected steps if provided
    errors = []
    new_model_files = []
    for step in selected_steps:
        found = False
        for f, metrics in metrics_dict.items():
            if metrics[0] == step:
                new_model_files.append(f)
                found = True
                break
        if not found:
            errors.append(str(step))

    if len(errors) != 0:
        print(f"Error: {', '.join(errors)}")
        
    metrics = [(f, metrics_dict[f]) for f in new_model_files] # (f, (step, test_acc, test_loss, train_acc, train_loss))
    # Find the best model based on the specified metric
    if best_metric == "accuracy":
        best_model_info = max(metrics, key=lambda x: x[1][1])  # x[1][1] is test_accuracy
    elif best_metric == "loss":
        best_model_info = min(metrics, key=lambda x: x[1][2])  # x[1][2] is test_loss
    else:
        raise ValueError("best_metric must be 'loss' or 'accuracy'")

    best_model_file = best_model_info[0] # str
    best_model_info = best_model_info[1] # (step, test_acc, test_loss, train_acc, train_loss)
    best_model_step = best_model_info[0] # int
    all_steps = [metrics_dict[f][0] for f in new_model_files]

    # ## The best model is not among those selected ??? Then we add it
    # if best_model_step != best_model_step_global :
    #     new_model_files.append(best_model_file_global)
    #     new_model_files = sorted_nicely(new_model_files)
    #     all_steps.append(best_model_step_global)
    #     all_steps = sorted_nicely(all_steps)

    return new_model_files, all_steps, (best_model_file_global, best_model_info_global), (best_model_file, best_model_info)

########################################################################################
########################################################################################

def get_all_checkpoints(
        checkpoint_path, fileName=None, just_files=False, selected_steps=None, 
        best_metric="loss", min_acc=0.05, max_acc=0.99, 
        model_file_name_regex=MODEL_FILE_NAME_REGEX, model_file_name_regex_match=MODEL_FILE_NAME_REGEX_MATCH
    ):

    assert best_metric in ['loss', 'accuracy'], "best_metric must be 'loss' or 'accuracy'"

    model_files = get_model_files(checkpoint_path, fileName, model_file_name_regex=model_file_name_regex)
    # Extract metrics once and store in a dictionary  
    # {file : (step, test_acc, test_loss, train_acc, train_loss)}
    metrics_dict = {
        f: extract_metrics(f, fileName=fileName, model_file_name_regex_match=model_file_name_regex_match) 
        for f in model_files
    } 

    new_model_files, all_steps, (best_model_file_global, best_model_info), (best_model_file, best_model_info) = filter_and_bestmodel(model_files, metrics_dict, selected_steps, best_metric)

    # if just_files : 
    #     return [os.path.join(checkpoint_path, f) for f in new_model_files]

    # all_models = {int(f.split(".pth")[0].split("_")[-1]) : torch.load(os.path.join(checkpoint_path, f)) for f in new_model_files}
    # return all_models

    if fileName is not None :
        statistics = torch.load(os.path.join(checkpoint_path, f"{fileName}.pth"))
        try :
            phases = get_training_phases(statistics["all_steps"], statistics["train"]['accuracy'], statistics["test"]['accuracy'], min_acc=min_acc, max_acc=max_acc)
        except KeyError :
            # Old version : dict_keys(['all_steps', 'train_losses', 'test_losses', 'train_accs', 'test_accs'])
            phases = get_training_phases(statistics["all_steps"], statistics["train_accs"], statistics["test_accs"], min_acc=min_acc, max_acc=max_acc)
        for i in range(4) : statistics[f"t_{i+1}"] = phases[i]
    else :
        statistics = None
        
    if just_files:
        best_model_file = os.path.join(checkpoint_path, best_model_file)
        return [os.path.join(checkpoint_path, f) for f in new_model_files], best_model_file, best_model_info, all_steps, statistics

    all_models = {metrics_dict[f][0] : torch.load(os.path.join(checkpoint_path, f), map_location='cpu') for f in tqdm(new_model_files)}
    
    best_model_step = best_model_info[0]
    best_model = all_models[best_model_step]

    return all_models, best_model, best_model_info, all_steps, statistics

########################################################################################
########################################################################################

def get_all_checkpoints_per_trials(
        all_checkpoint_paths, fileName, just_files=False, selected_steps=None, 
        best_metric="loss", min_acc=0.05, max_acc=0.99, 
        model_file_name_regex=MODEL_FILE_NAME_REGEX, model_file_name_regex_match=MODEL_FILE_NAME_REGEX_MATCH,
        verbose=False
    ):
    all_models = []
    all_models_per_step = []
    all_statistics = []

    n_model = len(all_checkpoint_paths)
    for i, checkpoint_path in enumerate(all_checkpoint_paths) :
        print(f"Model {i+1}/{n_model}")

        if verbose : 
            print(checkpoint_path)
            #print(os.listdir(checkpoint_path))

        models_per_step, best_model, best_model_info, all_steps, statistics = get_all_checkpoints(
            checkpoint_path, fileName, just_files, selected_steps, 
            best_metric, min_acc, max_acc,
            model_file_name_regex, model_file_name_regex_match
        )
        if verbose : print(best_model_info)
        #best_model = models_per_step[list(models_per_step.keys())[-1]]
        all_models.append(best_model)

        if not just_files: 
            models_per_step = [models_per_step[step] for step in all_steps]

        all_models_per_step.append(models_per_step)

        # statistics = torch.load(os.path.join(checkpoint_path, f"{fileName}.pth"))
        # phases = get_training_phases(statistics["all_steps"], statistics["train"]['accuracy'], statistics["test"]['accuracy'], min_acc=min_acc, max_acc=max_acc)
        # for i in range(4) : statistics[f"t_{i+1}"] = phases[i]

        all_statistics.append(statistics)
    
    #metrics_names = list(statistics.keys())

    if len(all_statistics) > 0 :
        all_statistics_dic = {}
        #
        for key_1 in ['train', 'test']:
            all_statistics_dic[key_1] = {}
            for key in statistics[key_1].keys():
                all_statistics_dic[key_1][key] = [statistics[key_1][key] for statistics in all_statistics ]
        #
        for key in statistics.keys():
            if key in ['train', 'test'] : continue
            all_statistics_dic[key] = [statistics[key] for statistics in all_statistics ]
    else :
        all_statistics_dic = {}
    
    return all_models, all_models_per_step, all_statistics_dic

########################################################################################
########################################################################################

def get_extrema_performance_steps(all_metrics):
    """
    Analyze the training and testing metrics to find the minimum train & test losses and 
    the maximum train & test accuracies, along with the steps at which they were achieved.
    
    Args:
        all_metrics (dict): A dictionary containing training and testing loss and accuracy data.
                            - all_metrics["train"]['loss'] : list of size T (training loss over time)
                            - all_metrics["test"]['loss'] : list of size T (testing loss over time)
                            - all_metrics["train"]['accuracy'] : list of size T (training accuracy over time)
                            - all_metrics["test"]['accuracy'] : list of size T (testing accuracy over time)
                            - all_metrics["all_steps"] : list of size T (list of step numbers)

    Returns:
        dict: A dictionary containing:
            - Minimum train loss and the first step at which it was achieved
            - Minimum test loss and the first step at which it was achieved
            - Maximum train accuracy and the first step at which it was achieved
            - Maximum test accuracy and the first step at which it was achieved
    """
    # Extract data from the dictionary
    train_loss = all_metrics["train"]['loss']
    test_loss = all_metrics["test"]['loss']
    train_accuracy = all_metrics["train"]['accuracy']
    test_accuracy = all_metrics["test"]['accuracy']
    steps = all_metrics["all_steps"]

    # Find the minimum train loss and the step at which it was achieved
    min_train_loss = min(train_loss)
    min_train_loss_step = steps[train_loss.index(min_train_loss)]

    # Find the minimum test loss and the step at which it was achieved
    min_test_loss = min(test_loss)
    min_test_loss_step = steps[test_loss.index(min_test_loss)]

    # Find the maximum train accuracy and the step at which it was achieved
    max_train_accuracy = max(train_accuracy)
    max_train_accuracy_step = steps[train_accuracy.index(max_train_accuracy)]

    # Find the maximum test accuracy and the step at which it was achieved
    max_test_accuracy = max(test_accuracy)
    max_test_accuracy_step = steps[test_accuracy.index(max_test_accuracy)]

    # Return the results in a dictionary
    return {
        "min_train_loss": min_train_loss,
        "min_train_loss_step": min_train_loss_step,
        "min_test_loss": min_test_loss,
        "min_test_loss_step": min_test_loss_step,
        "max_train_accuracy": max_train_accuracy,
        "max_train_accuracy_step": max_train_accuracy_step,
        "max_test_accuracy": max_test_accuracy,
        "max_test_accuracy_step": max_test_accuracy_step
    }
