import random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import copy
import math

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.utils import modular_division_1, modular_division_2, modular_division_2

dtype = torch.float32

VALID_OPERATORS = {
    "+": "addition",
    "-": "subtraction",
    "*": "muliplication",
    "/standard": "division",
    "/non_standard": "division",
    'gcd': 'gcd',
}

def division_non_standard(pairs):
    new_pairs = []
    zs = []
    for x, y in pairs :
        x_, y_, z_ = modular_division_1(x, y, p, q)
        new_pairs.append( (x_, y_) )
        zs.append(z_)
    return new_pairs, zs

def get_operator(p, q, operation):
    assert operation in VALID_OPERATORS.keys(), f"function don't makes {operation} datasets."

    addition = lambda x1, x2 : (x1 + x2) % q
    #addition = lambda x1, x2 : (x1**2 + x1 * x2) % q
    multiplication = lambda x1, x2 : (x1 * x2) % q
    division_standard = lambda x1, x2 : torch.tensor([modular_division_2(x.item(), y.item(), p, q) for x, y in zip(x1, x2)])
    gcd = lambda x1, x2 : torch.tensor([math.gcd(x1[i].item(), x2[i].item()) for i in range(len(x1))]) #% q

    if operation == '+': return addition
    elif operation == '*': return multiplication
    elif operation == '/standard': return division_standard
    #elif operation == '/non_standard': return division_non_standard
    elif operation == 'gcd': return gcd

######################### Generate dataset #########################

def routine_data(p, q, pairs, X_og, Y_og, r_train, noise_level, do_one_hot, seed):
    if seed is not None : 
        old_state_torch = torch.random.get_rng_state()
        old_state_np = np.random.get_state(legacy=True)
        old_state_random = random.getstate()

    #### Deterministic shuffle
    random.seed(seed)
    orderlist = list(range(len(pairs)))
    random.shuffle(orderlist)
    pairs = [pairs[i] for i in orderlist]

    X = torch.tensor(pairs)
    #Y = operator(X[:,0]**1, X[:,1]**1)
    Y = torch.tensor([Y_og[i] for i in orderlist])
    if do_one_hot : X = F.one_hot(X, num_classes=p)

    total_size = Y.shape[0] # p*(p+1)/2 if is_symmetric else p^2
    train_size = round(r_train * total_size)
    test_size = total_size - train_size

    n_noise = round(noise_level * train_size)
    ids = torch.arange(n_noise)
    torch.random.manual_seed(seed)
    random_labels = torch.randint(0, q, (n_noise,))
    labels_noise = copy.deepcopy(Y)
    labels_noise[:n_noise] = random_labels

    Y_noisy = copy.deepcopy(Y_og)
    for i in range(total_size):
        Y_noisy[orderlist[i]] = labels_noise[i]
    Y_noisy = Y_noisy.to(dtype=torch.long)#.to(device=device)

    X_og = X_og.to(dtype=dtype)#.to(device=device)
    Y_og = Y_og.to(dtype=torch.long)#.to(device=device)
    X_train = X[:train_size].to(dtype=dtype)#.to(device=device)
    Y_train = labels_noise[:train_size].to(dtype=torch.long)#.to(device=device)
    X_test = X[train_size:].to(dtype=dtype)#.to(device=device)
    Y_test = labels_noise[train_size:].to(dtype=torch.long)#.to(device=device)

    dataset_dict = {
        'X_train': X_train, 'Y_train': Y_train, 'X_test': X_test, 'Y_test': Y_test,
        'X_og': X_og, 'Y_og': Y_og, 'Y_noisy': Y_noisy, 'orderlist': orderlist,
        'p': p, 'r_train': r_train, 'noise_level': noise_level, "n_noise" : n_noise,
        "total_size" : total_size, "train_size" : train_size, "test_size" : test_size,
    }

    if seed is not None : 
        torch.set_rng_state(old_state_torch)
        np.random.set_state(old_state_np)
        random.setstate(old_state_random)

    #return dataset_dict

    vocab = None
    return X_train, Y_train, X_test, Y_test, vocab



def algorithmic_dataset(p:int, q:int, operation:str, r_train:float, is_symmetric:bool=False, do_one_hot:bool=True, noise_level:float=0, seed:int=42):

    min_x2 = 1 if operation in ['/standard', '/non_standard'] else 0
    pairs = [(i,j) for i in range(p) for j in range(max(min_x2, i) if is_symmetric else min_x2, p)]

    if operation == '/non_standard':
        pairs, zs = division_non_standard(pairs)
        X_og = torch.tensor(pairs)
        Y_og = torch.tensor(zs)
    else :
        operator = get_operator(p, q, operation)
        X_og = torch.tensor(pairs)
        Y_og = operator(X_og[:,0]**1, X_og[:,1]**1)

    if do_one_hot : X_og = F.one_hot(X_og, num_classes=p)

    return routine_data(p, q, pairs, X_og, Y_og, r_train, noise_level, do_one_hot, seed)


def algorithmic_dataset_many(p:int, q:int, operations:list, r_train:float, is_symmetrics:list=None, do_one_hot:bool=True, noise_level:float=0, seed:int=42):
    
    if is_symmetrics is None :
        is_symmetrics = [False]*len(operations)
    else :
        assert len(operations) == len(is_symmetrics)

    all_pairs = []
    X_og_s = []
    Y_og_s = []

    for k, operation in enumerate(operations) :
        min_x2 = 1 if operation in ['/standard', '/non_standard'] else 0
        pairs = [(i,j) for i in range(p) for j in range(max(min_x2, i) if is_symmetrics[k] else min_x2, p)]

        if operation == '/non_standard':
            pairs, zs = division_non_standard(pairs)
            X_og = torch.tensor(pairs)
            Y_og = torch.tensor(zs)
        else :
            operator = get_operator(p, q, operation)
            X_og = torch.tensor(pairs)
            Y_og = operator(X_og[:,0]**1, X_og[:,1]**1)

        all_pairs.extend(pairs)
        X_og_s.append(X_og)
        Y_og_s.append(Y_og)

    try:
        X_og = torch.concatenate(X_og_s, dim=0)
        Y_og = torch.concatenate(Y_og_s, dim=0)
    except AttributeError: #module 'torch' has no attribute 'concatenate':
        X_og = torch.cat(X_og_s, dim=0)
        Y_og = torch.cat(Y_og_s, dim=0)
    if do_one_hot : X_og = F.one_hot(X_og, num_classes=p)

    return routine_data(p, q, all_pairs, X_og, Y_og, r_train, noise_level, do_one_hot, seed)

#def routine_data_text(dataset_dict, p):
    # X_train = dataset_dict['X_train'].cpu().numpy().astype(int); Y_train = dataset_dict['Y_train'].cpu().numpy()
    # X_test = dataset_dict['X_test'].cpu().numpy().astype(int); Y_test = dataset_dict['Y_test'].cpu().numpy()
    # print("total_size train_size test_size n_noise")
    # print(dataset_dict["total_size"], dataset_dict["train_size"], dataset_dict["test_size"], dataset_dict["n_noise"])
def  routine_data_text(X_train, Y_train, X_test, Y_test, vocab, p) :

    operation = "op"
    vocab = [str(w) for w in range(p)] + [operation, "="]
    word_to_ids = {w : i for i, w in enumerate(vocab)}

    train_text = [ [str(x[0]), operation, str(x[1]), "="] for x in X_train]
    test_text = [ [str(x[0]), operation, str(x[1]), "="] for x in X_test]

    train_ids = [ [word_to_ids[w] for w in text]  for text in train_text]
    test_ids = [ [word_to_ids[w] for w in text] for text in test_text]

    #n_train, n_test = len(train_ids), len(test_ids)

    # tokenizer = ArithmeticTokenizer(tokens=vocab)
    # vocab_size = len(vocab)
    # n_classes = q

    return torch.LongTensor(train_ids), torch.LongTensor(Y_train), torch.LongTensor(test_ids), torch.LongTensor(Y_test), vocab

def algorithmic_dataset_text(p:int, q:int, operation:str, r_train:float, is_symmetric:bool=False, do_one_hot:bool=True, noise_level:float=0, seed:int=42):
    #dataset_dict = algorithmic_dataset(p, q, operation, r_train, is_symmetric, do_one_hot, noise_level, seed)
    #return routine_data_text(dataset_dict, p)

    X_train, Y_train, X_test, Y_test, vocab = algorithmic_dataset(p, q, operation, r_train, is_symmetric, do_one_hot, noise_level, seed)
    return routine_data_text(X_train.int().numpy(), Y_train.int().numpy(), X_test.int().numpy(), Y_test.int().numpy(), vocab, p)

def algorithmic_dataset_many_text(p:int, q:int, operations:list, r_train:float, is_symmetrics:list=None, do_one_hot:bool=True, noise_level:float=0, seed:int=42):
    # dataset_dict = algorithmic_dataset_many(p, q, operations, r_train, is_symmetrics, do_one_hot, noise_level, seed)
    # return routine_data_text(dataset_dict, p)

    X_train, Y_train, X_test, Y_test, vocab = algorithmic_dataset_many(p, q, operations, r_train, is_symmetrics, do_one_hot, noise_level, seed)
    return routine_data_text(X_train.int().numpy(), Y_train.int().numpy(), X_test.int().numpy(), Y_test.int().numpy(), vocab, p)

if __name__ == "__main__":
    p = 3 # 97
    q = p
    r_train = 1.

    operation='*'
    #X_train, y_train, X_test, y_test, vocab = algorithmic_dataset(p, q, operation, r_train, is_symmetric=False, do_one_hot=False, noise_level=0, seed=42)
    X_train, y_train, X_test, y_test, vocab = algorithmic_dataset_text(p, q, operation, r_train, is_symmetric=False, do_one_hot=False, noise_level=0, seed=42)

    operations = ['+', '/non_standard']
    operations = ['+', '*']
    #X_train, y_train, X_test, y_test, vocab = algorithmic_dataset_many(p, q, operations, r_train, is_symmetrics=[False]*len(operations), do_one_hot=False, noise_level=0, seed=42)
    X_train, y_train, X_test, y_test, vocab = algorithmic_dataset_many_text(p, q, operations, r_train, is_symmetrics=[False]*len(operations), do_one_hot=False, noise_level=0, seed=42)

    print(len(X_train), len(y_train))
    print(len(X_test), len(y_test))
    print(X_train, y_train)
    print(X_test, y_test)