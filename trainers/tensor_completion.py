
import torch
import numpy as np
import matplotlib.pyplot as plt
import math

from typing import List, Dict, Tuple, Set, Optional, Union, Any, Callable

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from loss_functions.utils import get_criterion
from trainers.trainer import run_experiments, basic_update_function, plus_inf
from plotters.training_curve import plot_loss_accs

from models.tensor_completion import get_compute_dU_and_dV


def get_other_metrics(model, X, Y, Y_hat, loss):
    G_U = model.U.grad
    return {"norm_gradient" : torch.norm(G_U, p="fro")}

def get_update_function(A, learning_rate, weight_decay):
    #def update_function(model, criterion, optimizer, get_loss, XE, Y):
    def update_function(model, criterion, optimizer, scheduler, get_loss, XE, Y):
        model.train()
        ############################################################
        ############################################################
        # loss, Y_hat = get_loss(model, XE, Y, criterion)
        # optimizer.zero_grad(set_to_none=True)
        # #loss.backward()
        # optimizer.step()
        ############################################################
        ############################################################
        compute_dU = get_compute_dU_and_dV(A, X=XE[:,0], E=XE[:,1], just_U=True)
        U = model.U.data
        G_U, Q, Delta = compute_dU(U, get_Q_and_Delta=True) # (d, r), (d, d)
        model.U.grad = G_U
        model.U.data = U - learning_rate * ( G_U + weight_decay * U)
        ############################################################
        ############################################################
        
        Y_hat = model(XE)
        #loss = torch.norm(Delta, p=2) ** 2 / (2 * len(Delta))
        loss = torch.norm((Y_hat-Y), p=2) ** 2 / (2 * len(Y))

        return loss, Y_hat

    return update_function

def find_power_interval(x):
    """
    Given a positive real number x, returns the smallest integer i such that:
    10^(i-1) <= x < 10^i
    
    Parameters:
    x (float): A positive real number
    
    Returns:
    int: The smallest integer i that satisfies the inequality
    """
    if x < 0:
        raise ValueError("Input must be a positive real number.")
    
    # Calculate i
    if x == 0 : return 0 # 0 < 10^0
    i = math.ceil(math.log10(x))
    return i + 1 if 10**i == x else i


def run_experiments_tensor_completion(args, max_epochs=10**20) :

    args, model, all_metrics = run_experiments(args)

    # if True :
    #     return args, model, all_metrics

    batch_x, batch_y = next(iter(train_loader))
    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
    batch_y_hat = None
    loss = None 

    U_t_0 = model.U.data
    # model.U.data = torch.zeros_like(U_t_0)
    t_0 = all_metrics["all_steps"][-1]
    i = find_power_interval(t_0) # smaller i such that 10^(i-1) <= t_0 < 10^i
    times = [j+i for j in range(100) if 10**(j+i)<=max_epochs]
    print(i, times)
    times = [10**t for t in times]
    factors = [(1-learning_rate_times_weight_decay)**t for t in times]
    print(factors)
    # Remove trailing zeros in factors
    while len(factors) > 0 and factors[-1] == 0:
        factors.pop()
        times.pop()
    # Append one zero (t = infinity)
    factors.append(0)
    times.append(times[-1] * 10)

    n_steps = len(all_metrics["all_steps"]) + len(times)
    for (t, factor) in zip(times, factors) :
      
        cur_step = t # eval_period
        model.U.data = factor * U_t_0

        criterion = get_criterion(criterion_str).to(device)
        train_loss, train_acc, all_corrects_train = eval_model(model, train_loader_for_eval, criterion, device, loss_threshod)
        test_loss, test_acc, all_corrects_test = eval_model(model, test_loader, criterion, device, loss_threshod)
        all_metrics["train_losses"].append(train_loss)
        all_metrics["test_losses"].append(test_loss)
        all_metrics["train_accs"].append(train_acc)
        all_metrics["test_accs"].append(test_acc)
        all_metrics["all_steps"].append(cur_step)
        all_metrics["steps_epoch"][cur_step] = cur_step

        if get_other_metrics is not None :
            other_metrics = get_other_metrics(model, batch_x, batch_y, batch_y_hat, loss)
            for k, v in other_metrics.items() :
                all_metrics[k].append(v)
                      
        # Update correct_step tensors
        correct_steps_train = all_metrics["correct_steps_train"]
        correct_steps_test = all_metrics["correct_steps_test"]
        correct_steps_train[(all_corrects_train == 1) & (correct_steps_train == plus_inf)] = cur_step
        correct_steps_test[(all_corrects_test == 1) & (correct_steps_test == plus_inf)] = cur_step

        if  verbose :
            to_print = f"\n Step: {cur_step}/{n_steps} | Train Acc: {train_acc:.6f} | Train Loss: {train_loss:.6f}"
            to_print += f" | Test Acc: {test_acc:.6f} | Test Loss: {test_loss:.6f}"
            to_print += ' | ' + ' | '.join(f'{name}: {value}' for name, value in other_metrics.items())
            print(to_print)

        exp_name = get_exp_name_function(exp_id)
        dpf=f"{exp_dir}/{exp_name}"
        torch.save(model, f"{dpf}/{fileName}_model_{cur_step}_acc={test_acc}_loss={test_loss}.pth")
        to_save = {k:v for k, v in all_metrics.items()}
        to_save["steps_epoch"]=all_metrics["steps_epoch"]
        to_save["correct_steps_train"] = correct_steps_train
        to_save["correct_steps_test"] = correct_steps_test
        torch.save(to_save, f"{dpf}/{fileName}.pth")
        
    ###
    rows, cols = 1, 1
    figsize = (6, 4)
    fig = plt.figure(figsize=(cols * figsize[0], rows * figsize[1]))
    ax = fig.add_subplot(rows, cols, 1)
    ax1, ax2 = plot_loss_accs(
        ax, 
        all_metrics["all_steps"], 
        all_metrics["train_losses"], all_metrics["test_losses"], 
        all_metrics["train_accs"], all_metrics["test_accs"], 
        linewidth_1=2.5, linewidth_2=2.5, plot_times=False, log=True)
    ax1.set_yscale("log")
    # Adjust layout at the end
    fig.tight_layout()
    # Adjust spacing manually if needed (left, bottom, right, top, wspace between subplots, hspace between subplots)
    plt.subplots_adjust(left=0.025, bottom=None, right=0.95, top=None, wspace=0.20, hspace=None)
    #
    plt.savefig(f"{exp_dir}/{exp_name}/{fileName}_infinity" + '.pdf', dpi=300, bbox_inches='tight', format='pdf')
    if verbose :
        plt.show()
    else :
        plt.close()

    return exp_id, model, all_metrics, all_models




if __name__ == "__main__":
    
    DIR_PATH_FIGURES="D:/Canada/MILA/UdeM/Cours/6_Fall_2024/grokking/Test_Trainer"
    os.makedirs(DIR_PATH_FIGURES, exist_ok=True)

    from data.utils import split_and_create_data_loader
    
    from optimizers.optim import get_optimizer_str
    from trainers.mlp_like_algorithmic_data_trainer import get_loss, eval_model_classification, eval_model_regression

    device = 'cpu' # "cuda" if torch.cuda.is_available() else "cpu"

    # Data 
    from data.tensor_completion import data_tensor_completion, generate_matrix_given_rank
    p=97
    p=31
    p=5
    d=p

    # # Multiplication table
    # u = torch.arange(0, p).unsqueeze(-1) / (p-1) #p # (d, d)
    # A = u @ u.T

    #A = generate_matrix_given_rank(rank=1, d=d, p=p, sigma=None, seed=42).float()
    A = generate_matrix_given_rank(rank=1, d=d, p=None, sigma=1.0, seed=42).float()

    rank_A = np.linalg.matrix_rank(A)

    print(A.shape, rank_A)
    print(A[:5,:5], "\n", A[:5,:5] * (p-1)**2 * rank_A)

    r_train=0.05
    noise_proportion=0.0 # Replace a proportion  of y_train with random elements.
    data_seed=42 * 1

    data_case = 1
    if data_case == 1:
        # case 1
        E, y = data_tensor_completion(A, one_hot=True, seed=data_seed) # (N, 2, d), (N, 1)
        X = torch.stack([E, E], dim=1) # (N, 2, 2, d)
    elif data_case == 2 :
        # case 2
        X = torch.randn((d*d, 2, d)) # (N, 2, d)
        y = torch.diagonal(X[:,0] @ A @ X[:,1].T) # (N,)
        y = y.unsqueeze(1) # (N, 1)
        X = torch.stack([X, X], dim=1) # (N, 2, 2, d)
    elif data_case == 3 :
        # case 3
        E, y = data_tensor_completion(A, one_hot=True, seed=data_seed) # (N, 2, d), (N, 1)
        X = torch.randn(E.shape) # (N, 2, d)
        X = torch.stack([X, E], dim=1) # (N, 2, 2, d)


    batch_size=2**13
    eval_batch_size=2**13
    train_loader, train_loader_for_eval, test_loader = split_and_create_data_loader(
        X, y, train_pct=r_train, batch_size=batch_size, eval_batch_size=eval_batch_size, random_state=data_seed, balance=False)

    ## Model
    from models.tensor_completion import MatrixFactorization_UUT_VVT, MatrixFactorization_UUT, MatrixFactorization_UV
    init_scale=20

    def create_model(fileName, init_scale=1.0, exp_id=None):
        # Model
        r=p# None
        if fileName == "UUT_VVT" :
            model = MatrixFactorization_UUT_VVT(alpha=init_scale, d=p, r=r)
        elif fileName == "UUT" :
            model = MatrixFactorization_UUT(alpha=init_scale, d=p, r=r)
        elif fileName == "UV" :
            model = MatrixFactorization_UV(alpha=init_scale, d=p, r=r)
        return model#.to(device)

    
    ## Hyperparams
    learning_rate = 1e-4
    weight_decay = 1e-4
    #weight_decay = (1 - 1e-1 ) / learning_rate # fast convergence
    #weight_decay = 1e-6 / learning_rate # slow convergence

    print("weight_decay * learning_rate : ", weight_decay * learning_rate)
    assert weight_decay * learning_rate <= 1

    optimizer_name = "sgd"
    #optimizer_name = "momentum"
    #optimizer_name = "adamw"
    optimizer_str = get_optimizer_str(optimizer_name, learning_rate, weight_decay, momentum=0.9, beta1=0.9, beta2=0.99)
    print(optimizer_str)

    scheduler_str="none"

    criterion_str = "square_loss_regression"
    # criterion_str = "absolute_loss_regression"

    get_exp_name_function = lambda exp_id : f'p={p}-d={d}-rtrain={r_train}-init_scale={init_scale}-id={exp_id}'

    n_epochs=10**3
    eval_first=10**1 # 1
    eval_period=10**1
    print_step=10**1
    put_model_in_dic_step=10**4
    save_step=10**1
    early_stopping_str = "monitor=train_acc,stopping_threshold=2.0,patience=2"
    verbose=False


    fileName="UUT"
    exp_dir = f"{DIR_PATH_FIGURES}/{fileName}"
    os.makedirs(exp_dir, exist_ok=True)

    exp_id = 0

    exp_id, model, all_metrics, all_models = run_experiments_tensor_completion(
        train_loader, train_loader_for_eval, test_loader,
        init_scale, exp_dir, fileName, exp_id, device,
        get_exp_name_function, create_model, optimizer_str, scheduler_str, criterion_str, get_loss,
        eval_model_regression, n_epochs,
        #
        learning_rate * weight_decay,
        get_update_function(A, learning_rate, weight_decay),
        get_other_metrics,
        #
        eval_first, eval_period, print_step, put_model_in_dic_step, save_step, early_stopping_str,
        loss_threshod=1e-4,
        verbose=True,
        max_epochs=n_epochs * 10**3
        )