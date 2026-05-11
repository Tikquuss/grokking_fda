import torch
import torch.nn.functional as F

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from typing import List, Dict, Tuple, Set, Optional, Union, Any, Callable

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from plotters.training_curve import plot_loss_accs
from plotters.utils import get_twin_axis
from trainers.trainer import basic_update_function, run_experiments, train_m_models

from plotters.utils import FIGSIZE, LINEWIDTH, FONTSIZE

########################################################################################
########################################################################################

def get_get_loss(lambda_self_modeling):
    def get_loss(model, batch_x, batch_y, criterion) :
        self_model, model = model[1], model[0]
        model.train()
        self_model.train()

        scores, h = model(batch_x, activation=True)

        batch_y = batch_y.squeeze()
        scores = scores.squeeze()

        # # Reshape batch_y to (batch_size, 1) if it's (batch_size,)
        # if batch_y.dim() == 1:
        #     batch_y = batch_y.unsqueeze(1) # (batch_size, _)
        # # Ensure scores also have the same shape as batch_y
        # if scores.shape != batch_y.shape:
        #     scores = scores.view_as(batch_y) # (batch_size, _)

        loss = criterion(scores, batch_y)

        if lambda_self_modeling is not None : 
            loss = loss + lambda_self_modeling * F.mse_loss(self_model(h), h) / 2
        return loss, scores

    return get_loss

########################################################################################
########################################################################################

@torch.no_grad()
def eval_model_classification(model, loader, criterion, device, threshod=None):
    self_model, model = model[1], model[0]
    model.eval()
    self_model.eval()

    acc = 0
    loss = 0
    loss_sm = 0
    n = 0
    all_corrects = []
    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        scores, h = model(batch_x, activation=True)
        scores = scores.squeeze()
        #print(scores.shape, batch_y.max())
        n += batch_x.shape[0]
        loss += criterion(scores, batch_y).item() * batch_x.shape[0]
        _, preds = scores.max(1)
        corrects = (preds == batch_y).int()
        acc += corrects.sum().item()
        all_corrects.append(corrects.cpu()) # (bs,)

        loss_sm += F.mse_loss(self_model(h), h).item() * batch_x.shape[0] / 2

    all_corrects = torch.cat(all_corrects) # (N,)
    return {"loss" : loss / n, "accuracy": acc / n, "loss_sm": loss_sm / n}, all_corrects


########################################################################################
########################################################################################

def get_other_metrics_SM(model, X, Y, Y_hat, loss):
    r = {}

    theta = torch.cat([W.data.flatten() for W in model[0].parameters()])
    r["norm_theta"] = torch.norm(theta, p="fro").item()
    theta_grad = torch.cat([W.grad.flatten() for W in model[0].parameters()])
    r["norm_grad_theta"] = torch.norm(theta_grad, p="fro").item()

    g = model[1]
    theta = torch.cat([W.data.flatten() for W in g.parameters()])
    r["norm_SM"] = torch.norm(theta, p="fro").item()
    theta_grad = torch.cat([W.grad.flatten() for W in g.parameters()])
    r["norm_grad_SM"] = torch.norm(theta_grad, p="fro").item()

    #W = g.weight.data.cpu()
    W, b, _, _ = g.reduce_to_linear()
    r["g_vs_Id"] = torch.norm(W.cpu() - torch.eye(W.shape[0]), p="fro").item()
        
    return r

########################################################################################
########################################################################################

def plot_loss_accs_SM(
    statistics, fileName=None, dpf=None, show=True, log=False, multiple_runs=False,
    figsize=FIGSIZE, linewidth=LINEWIDTH, fontsize=FONTSIZE
    ):
    
    rows, cols = 2, 3
    fig = plt.figure(figsize=(cols * figsize[0], rows * figsize[1]))
    color_1 = 'tab:blue' # #1f77b4
    color_2 = 'tab:red' # #d62728
    
    same_steps = False
    if multiple_runs :
        all_steps = statistics["all_steps"]
        same_steps = all(len(steps) == len(all_steps[0]) for steps in all_steps) # Check if all runs have the same number of steps
        if same_steps :
            all_steps = np.array(all_steps[0]) + 1e-0 # Add 1e-0 to avoid log(0)
        else :
            all_steps = [np.array(steps) + 1e-0 for steps in all_steps] # Add 1e-0 to avoid log(0)
            color_indices = np.linspace(0, 1, len(all_steps))
            colors = plt.cm.viridis(color_indices)
    else :
        all_steps = np.array(statistics["all_steps"]) + 1e-0

    # ax = fig.add_subplot(rows, cols, 1)
    # plot_loss_accs(ax, all_steps, statistics["train"]["loss"], statistics["test"]["loss"], statistics["train"]["accuracy"], statistics["test"]["accuracy"], linewidth_1=2.5, linewidth_2=2.5, plot_times=False, log=log)
    # ax.set_xlabel("", fontsize=15)
    # ax.set_title("Loss & Accuracy", fontsize=15)

    for i, key in enumerate(["accuracy", "loss", "loss_sm"]) :
        ax = fig.add_subplot(rows, cols, i+1)
        _, ax, _ = get_twin_axis(ax=ax, no_twin=True)
        if multiple_runs :
            zs = np.array(statistics["train"][key])
            if same_steps :
                zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
                #ax.errorbar(all_steps, zs_mean, yerr=zs_std, fmt=f'-', color=color_1, label=f"Train", lw=linewidth)
                ax.plot(all_steps, zs_mean, '-', color=color_1, label=f"Train", lw=linewidth)
                ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_1, alpha=0.2)
            else :  
                for j, z in enumerate(zs) :
                    ax.plot(all_steps[j], z, '-', color=colors[j], label=f"Train", lw=linewidth/2)

            zs = np.array(statistics["test"][key])
            if same_steps :
                zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
                ax.plot(all_steps, zs_mean, '-', color=color_2, label=f"Test", lw=linewidth)
                ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_2, alpha=0.2)
            else :  
                for j, z in enumerate(zs) :
                    ax.plot(all_steps[j], z, '--', color=colors[j], label=f"Test", lw=linewidth/2)

        else :
            ax.plot(all_steps, statistics["train"][key], "-", color=color_1,  label=f"Train", lw=linewidth) 
            ax.plot(all_steps, statistics["test"][key], "-", color=color_2,  label=f"Test", lw=linewidth) 

        if log : ax.set_xscale('log')
        ax.tick_params(axis='y', labelsize='x-large')
        ax.tick_params(axis='x', labelsize='x-large')
        #ax.set_xlabel("Training Steps", fontsize=fontsize)
        if key=="accuracy": s = "Accuracy"
        if key=="loss": s = "Loss"
        if key=="loss_sm": s = "Self modeling (SM) loss"
        #ax.set_ylabel(s, fontsize=fontsize)
        ax.set_title(s, fontsize=fontsize)
        if multiple_runs and (not same_steps) :
            legend_elements = [Line2D([0], [0], color='k', lw=linewidth, linestyle='-', label='Train'),
                            Line2D([0], [0], color='k', lw=linewidth, linestyle='--', label='Test')]
            ax.legend(handles=legend_elements, fontsize=fontsize)
        else :
            ax.legend(fontsize=fontsize)


    ax = fig.add_subplot(rows, cols, 4)
    _, ax, _ = get_twin_axis(ax=ax, no_twin=True)
    if multiple_runs :
        zs = np.array(statistics["norm_theta"])
        if same_steps :
            zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
            ax.plot(all_steps, zs_mean, '-', color=color_1, label=f"Model", lw=linewidth)
            ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_1, alpha=0.2)
        else :  
            for j, z in enumerate(zs) :
                ax.plot(all_steps[j], z, '-', color=colors[j], label=f"Model", lw=linewidth/2)

        zs = np.array(statistics["norm_SM"])
        if same_steps :
            zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
            ax.plot(all_steps, zs_mean, '-', color=color_2, label=f"SM", lw=linewidth)
            ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_2, alpha=0.2)
        else :  
            for j, z in enumerate(zs) :
                ax.plot(all_steps[j], z, '--', color=colors[j], label=f"SM", lw=linewidth/2)
    else:
        ax.plot(all_steps, statistics["norm_theta"], "-", color=color_1, label=f"Model", lw=linewidth) 
        ax.plot(all_steps, statistics["norm_SM"], "-", color=color_2, label=f"SM", lw=linewidth) 
    if log : ax.set_xscale('log')
    ax.tick_params(axis='y', labelsize='x-large')
    ax.tick_params(axis='x', labelsize='x-large')
    ax.set_xlabel("Training Steps", fontsize=fontsize)
    #ax.set_ylabel("Norm Params", fontsize=fontize)
    ax.set_title("Norm Params", fontsize=fontsize)
    if multiple_runs and (not same_steps) :
        legend_elements = [Line2D([0], [0], color='k', lw=linewidth, linestyle='-', label='Model'),
                        Line2D([0], [0], color='k', lw=linewidth, linestyle='--', label='SM')]
        ax.legend(handles=legend_elements, fontsize=fontsize)
    else :
        ax.legend(fontsize=fontsize)


    ax = fig.add_subplot(rows, cols, 5)
    _, ax, _ = get_twin_axis(ax=ax, no_twin=True)
    if multiple_runs :
        zs = np.array(statistics["norm_grad_theta"])
        if same_steps :
            zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
            ax.plot(all_steps, zs_mean, '-', color=color_1, label=f"Model", lw=linewidth)
            ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_1, alpha=0.2)
        else :  
            for j, z in enumerate(zs) :
                ax.plot(all_steps[j], z, '-', color=colors[j], label=f"Model", lw=linewidth/2)

        zs = np.array(statistics["norm_grad_SM"])
        if same_steps :
            zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
            ax.plot(all_steps, zs_mean, '-', color=color_2, label=f"SM", lw=linewidth)
            ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_2, alpha=0.2)
        else :  
            for j, z in enumerate(zs) :
                ax.plot(all_steps[j], z, '--', color=colors[j], label=f"SM", lw=linewidth/2)
    else:
        ax.plot(all_steps, statistics["norm_grad_theta"], "-", color=color_1, label=f"Model", lw=linewidth)  
        ax.plot(all_steps, statistics["norm_grad_SM"], "-", color=color_2, label=f"SM", lw=linewidth)
    if log : ax.set_xscale('log')
    ax.tick_params(axis='y', labelsize='x-large')
    ax.tick_params(axis='x', labelsize='x-large')
    ax.set_xlabel("Training Steps", fontsize=fontsize)
    #ax.set_ylabel("Norm Gradient", fontsize=fontsize)
    ax.set_title("Norm Gradient", fontsize=fontsize)
    if multiple_runs and (not same_steps) :
        legend_elements = [Line2D([0], [0], color='k', lw=linewidth, linestyle='-', label='Model'),
                        Line2D([0], [0], color='k', lw=linewidth, linestyle='--', label='SM')]
        ax.legend(handles=legend_elements, fontsize=fontsize)
    else :
        ax.legend(fontsize=fontsize)

    ax = fig.add_subplot(rows, cols, 6)
    _, ax, _ = get_twin_axis(ax=ax, no_twin=True)
    if multiple_runs :
        zs = np.array(statistics["g_vs_Id"])
        if same_steps :
            zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
            ax.plot(all_steps, zs_mean, '-', color=color_1, label=f"SM - Id", lw=linewidth)
            ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_1, alpha=0.2)
        else :  
            for j, z in enumerate(zs) :
                ax.plot(all_steps[j], z, '-', color=colors[j], label=f"SM - Id", lw=linewidth/2)
    else:
        ax.plot(all_steps, statistics["g_vs_Id"], "-", color=color_1, label=f"SM - Id", lw=linewidth)   
    if log : ax.set_xscale('log')
    ax.tick_params(axis='y', labelsize='x-large')
    ax.tick_params(axis='x', labelsize='x-large')
    ax.set_xlabel("Training Steps", fontsize=fontsize)
    #ax.set_ylabel("SM - Id", fontsize=15)
    #ax.set_title("SM - Id", fontsize=15)
    if multiple_runs and (not same_steps) :
        legend_elements = [Line2D([0], [0], color='k', lw=linewidth, linestyle='-', label='SM - Id')]
        ax.legend(handles=legend_elements, fontsize=fontsize)
    else :
        ax.legend(fontsize=fontsize)

    # # # Adjust layout at the end
    # fig.tight_layout()
    # # # Adjust spacing manually if needed (left, bottom, right, top, wspace between subplots, hspace between subplots)
    # plt.subplots_adjust(left=0.025, bottom=None, right=0.95, top=None, wspace=0.20, hspace=None)

    if fileName is not None :
        if dpf is None : dpf=DIR_PATH_FIGURES
        os.makedirs(dpf, exist_ok=True)
        plt.savefig(f"{dpf}/{fileName}"  + '.pdf', dpi=300, bbox_inches='tight', format='pdf')

    if show : plt.show()
    else : plt.close()
    

########################################################################################
########################################################################################

def run_experiments_SM(args) :
    """
    args = {
        "train_loader": DataLoader,  # Training data loader
        "train_loader_for_eval": DataLoader,  # Training data loader (for evaluation)
        "test_loader": DataLoader,  # Test/Val data loader
        "init_scale": float,  # Float value for the initialization scale
        "exp_dir": str,  # Experiment directory path ("/path/to/experiment")
        "fileName": str,  # Filename (CNN, MLP, etc.)
        "exp_id": object,  # Experiment ID (e.g., 0, 1, etc.)
        "device": str ,  # device (cpu, cuda, cuda:0, etc)
        "get_exp_name_function": Callable,  # Function to get the experiment name
        "create_model": Callable,  # Callable to create the model
        "optimizer_str": str,  # Optimizer name and params (e.g., 'sgd,lr=0.1,momentum=0,weight_decay=0.1')
        "scheduler_str": str,  # Scheduler name and params (e.g., 'step_lr,step_size=30,gamma=0.1')
        "criterion_str": str,  # Loss criterion (eg., 'cross_entropy')
        "get_loss": get_loss,  # Callable to get the loss
        "eval_model": eval_model,  # Callable to evaluate the model
        "n_epochs": int,  # Number of training epochs
        "update_function": Callable(default=basic_update_function),  # Update function
        "get_other_metrics": Callable(default=None),  # Callable for additional metrics, if needed
        "seed": int(default=0),  # Seed for reproducibility
        "eval_first": int(default=1),  # Number of consecutive evaluation step at the beginning of training
        "eval_period": int(default=1),  # Evaluation frequency
        "print_step": int(default=1),  # Print frequency
        "save_model_step": int(default=1),  # Step interval to save model checkpoints
        "save_statistic_step": int(default=1),  # Step interval to statistics (train/test loss, accuracy, etc.)
        "early_stopping_str": str(default=""),  # Early stopping configuration (if applicable)
        "loss_threshod": float(default=1e-6),  # Threshold for loss in the regression case
        "verbose": bool(default=True),  # Verbosity of the training
        "show": bool(default=True),  # Whether to show plots or not
        "log": bool(default=False),  # Whether to plot the loss in log scale or not
    }
    """

    show = args.get('show', True)
    args['show'] = False
    args, model, all_metrics = run_experiments(args)

    # all_models, best_model, best_model_info, all_steps = get_all_checkpoints(args['checkpoint_path'], just_files=False, selected_steps=None, best_metric="loss")
    # statistics = torch.load(os.path.join(args['checkpoint_path'], f"{fileName}.pth"))
    # plot_loss_accs_SM(statistics, fileName=args['fileName'], dpf=args['checkpoint_path'], show=show, log=args.get('log', False))

    plot_loss_accs_SM(all_metrics, fileName=args['fileName'], dpf=args['checkpoint_path'], show=show, log=args.get('log', False))

    return args, model, all_metrics

########################################################################################
########################################################################################

if __name__ == "__main__":
    
    DIR_PATH_FIGURES="D:/Canada/MILA/UdeM/Cours/6_Fall_2024/grokking/Test_Trainer_sm"
    os.makedirs(DIR_PATH_FIGURES, exist_ok=True)

    from data.utils import split_and_create_data_loader, create_data_loader, replace_random_elements
    from data.data_teacher_student import generate_data_teacher_student
    from optimizers.optim import get_optimizer_str
    from trainers.utils import get_all_checkpoints, get_all_checkpoints_per_trials
    from models.mlp import MLP


    args = {}    
    args['seed'] = 42


    ### Classifition
    args["eval_model"] = eval_model_classification
    args["criterion_str"] = "cross_entropy_loss,reduction=mean"
    #args["criterion_str"] = "square_loss_classification,apply_softmax=False,k=1.0,M=1.0,reduction=mean"
    #args["criterion_str"] = "absolute_loss_classification,apply_softmax=False,k=1.0,M=1.0,reduction=mean"
    #args["criterion_str"] = "hinge_loss,margin=1.0,squared_hinge_loss=False,reduction=mean"

    ### Data
    args["device"] = 'cpu' # "cuda" if torch.cuda.is_available() else "cpu"
    d, C = 5, 3
    N = 10**2 * 5
    data_seed = 42
    r_train = 0.12 # x100%
    noise_proportion = 0.
    batch_size = 2**4 # 2**13
    eval_batch_size = 2**13

    X, Y, teacher = generate_data_teacher_student(
        N=N, student_d=d, teacher_d=d, C=C,   
        num_hidden_layers_mlp=1, width_multiplier_mlp=2, 
        #activation = torch.nn.ReLU,  
        activation = torch.nn.Tanh,
        init_scale=1.0,  
        balance=True, normalize=True,
        data_seed=data_seed,
        model_seed_teacher=42,
        device=args["device"],
    )
    #print(teacher)
    
    
    # Split
    train_loader, train_loader_for_eval, test_loader = split_and_create_data_loader(
        X, Y, r_train=r_train, batch_size=batch_size, eval_batch_size=eval_batch_size, random_state=0, balance=False)
    X_train, y_train_clean = train_loader.dataset.tensors[0], train_loader.dataset.tensors[1]
    X_test, y_test = test_loader.dataset.tensors[0], test_loader.dataset.tensors[1]
    # Noise
    y_train = replace_random_elements(y=y_train_clean, p=noise_proportion, C=C, ensure_different=True, seed=data_seed)
    # Loader
    args['train_loader'], args['train_loader_for_eval'], args['test_loader'] = create_data_loader(X_train, y_train, X_test, y_test, batch_size, eval_batch_size, verbose=True)
    
    ### Model
    args["init_scale"]=1.0
    def create_model(args):
        widths = [d, d, C]
        model = MLP(
            widths, activation_class=None, bias=True, bias_classifier=False, dropout=0.0, 
            init_scale=args["init_scale"], init_params=True, last_layer_zero_init=True, seed=None, alpha=1.0, beta=1.0)

        self_model = MLP(widths=[d, d], bias=False, bias_classifier=False, init_params=True, last_layer_zero_init=False, seed=None)
        return model, self_model
    args["create_model"]=create_model
    
    ## Hyperparams
    learning_rate = 1e-1
    weight_decay = 1e-4
    optimizer_name = "sgd"
    optimizer_name = "momentum"
    optimizer_name = "adamw"
    optimizer_str = get_optimizer_str(optimizer_name, learning_rate, weight_decay, momentum=0.9, beta1=0.9, beta2=0.99)
    print(optimizer_str)

    learning_rate_SM = learning_rate
    weight_decay_SM = 0.01
    lambda_SM = 1.0
    optimizer_str_SM = get_optimizer_str(optimizer_name, learning_rate, weight_decay_SM, momentum=0.9, beta1=0.9, beta2=0.99)

    args.update({
        "optimizer_str": [optimizer_str, optimizer_str_SM], 
        "scheduler_str": "none", 
    })
    args['get_loss'] = get_get_loss(lambda_self_modeling=lambda_SM)


    get_exp_name_function = lambda exp_id : f'd={d}-C={C}-rtrain={r_train}-init_scale={init_scale}-id={exp_id}'
    def get_exp_name_function(args):
        exp_id = args['exp_id']
        s = f"id={exp_id}-d={d}-C={C}-rtrain={r_train}-init_scale={args['init_scale']}"
        s += f"-wd={weight_decay}-wd_SM={weight_decay_SM}-lr={learning_rate}-lr_SM={learning_rate_SM}-lambda_SM={lambda_SM}"
        return s
    args["get_exp_name_function"] = get_exp_name_function

    args.update({
        "n_epochs" : 10**2 * 2,
        "eval_first": 10**1,
        "eval_period": 10**1,
        "print_step": 10**2,
        "save_model_step":10**2,  
        "save_statistic_step":10**2, 
        "early_stopping_str": "monitor=test_accuracy,stopping_threshold=1.0,patience=2",
        "loss_threshod": 1e-6,
        "verbose": True,
        "show": True,
    })

    args['fileName'] = "Linear"
    args['exp_dir'] = f"{DIR_PATH_FIGURES}/{args['fileName']}"
    os.makedirs(args['exp_dir'], exist_ok=True)
    args['exp_id'] = 0
   
    args['get_other_metrics'] = get_other_metrics_SM

    args["plot_loss_accs"] = plot_loss_accs_SM

    ######################################################
    ######################################################

    # args, model, all_metrics = run_experiments_SM(args)
    
    # all_models, best_model, best_model_info, all_steps = get_all_checkpoints(args['checkpoint_path'], just_files=False, selected_steps=None, best_metric="loss")
    # statistics = torch.load(os.path.join(args['checkpoint_path'], f"{args['fileName']}.pth"))
    # print("len(all_steps), all_steps:")
    # print(len(all_steps), all_steps)

    ######################################################
    ######################################################

    # args['run_experiments'] = run_experiments_SM
    # args.update({
    #     'X_train': X_train, 'y_train': y_train, 'X_test': X_test, 'y_test': y_test,
    #     'batch_size': batch_size, 'eval_batch_size': eval_batch_size,
    # })
    # args.update({"min_acc": 0.05, "max_acc": 0.99, "just_files": True,  "best_metric" : "accuracy"})
    
    # args["M"] = 2
    # args['show'] = False
    # all_models, all_models_per_step, statistics, all_exp_ids = train_m_models(args)

    # plot_loss_accs_SM(statistics, fileName=None, dpf=None, show=True, log=False, multiple_runs=True)

    ######################################################
    ######################################################

    # from trainers.scaling import scale_random

    # args['run_experiments'] = run_experiments_SM
    # args.update({
    #     'X_train': X_train, 'y_train': y_train, 'X_test': X_test, 'y_test': y_test,
    #     'batch_size': batch_size, 'eval_batch_size': eval_batch_size,
    # })

    # args.update({
    #     'T': 2, # Number of trials
    #     'M': 1, # Number of models per trials
    #     'fractions': [0.1, 1.0], # Fractions of training data to consider
    #     'data_seed': None, # Seed for data selection
    # })

    # performance_metrics = scale_random(args)


