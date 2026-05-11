import torch
import numpy as np

from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader, Dataset

import math

########################################################################################
########################################################################################

def modular_division_1(x: int, y: int, p: int, q: int):
    """
    Compute z = (x / y) % q for 0 <= x, y < p.
    This is finding z in [0, q-1] such that (z * y) = x % q
    """
    z_ = x #% q
    x_ = (y * z_) % p
    z_ = x % q
    return (x_, y, z_) 

def modular_division_2(x: int, y: int, p: int, q: int):
    """
    #https://www.geeksforgeeks.org/modular-division/
    
    Compute z = (x / y) % q for 0 <= x, y < p.

    Fermat's little theorem: If p is prime and does not divide n, then n^{p−1} ≡ 1 (mod p).

    A simple consequence of Fermat's little theorem is that if n is prime, then n^{−1} ≡ n^{p−2} (mod p) 
    is the multiplicative inverse of 0 < n < p.
    More generally, from Euler's theorem, if n and m are coprime, then n^{−1} ≡ c^{φ(m)}−1 (mod m).
    """
    if math.gcd(y, p) != 1: return -1
    x = x % p
    # If y and p are relatively prime, then modulo inverse is y^(p-2) mod p
    y_inverse = pow(y, p - 2, p)
    z = (x*y_inverse) % q
    return z

def modular_division_3(x: int, y: int, p: int, q: int):
    """
    Compute z = (x / y) % q for 0 <= x, y < p.
    z = (x / y) % q is by definition the z that satisfies (y * z) % q = x % q.

    (1) The first step is to find y^{-1} such that (y * y^{-1}) % p = 1.
    (2) Once we have the modular inverse y^{-1}, compute z = (x * y^{-1}) % q.

    It's important to note that modular inverses only exist when y and p are coprime
    (i.e., their greatest common divisor is 1). If y and p are not coprime, then the modular 
    inverse does not exist, and we cannot perform modular division using this method.

    If p is a prime number, then for any integer y such that 1 <= y < p (i.e. y != 0), the modular 
    inverse y^{-1} always exists. This property holds because every integer y in the range 1 <= y < p 
    is coprime with p, except for y = 1 and y = p - 1. For y = 1, y^{-1} is trivially 1, and for 
    y = p - 1, y^{-1} is p - 1 itself.

    If y >= p, then it's not possible to compute the modular inverse of y modulo p because y is not in the 
    valid range. In this case, we typically need to reduce y % p first to bring it into the valid range 
    before attempting to find the modular inverse.
    """
    # Handle the case when y >= p
    if y >= p: y %= p
    # Check if y and p are coprime
    if math.gcd(y, p) != 1:
        # Modular inverse does not exist
        return -1
    # Compute the modular inverse of y modulo p
    y_inverse = pow(y, -1, p)
    # Compute z = (x * y_inverse) % q
    z = (x * y_inverse) % q
    return z

########################################################################################
########################################################################################

def one_hot_to_token(x_y_one_hot, tokenizer=None):
    # x_y_one_hot :  (2, p)
    if 'numpy' in str(type(x_y_one_hot)) :
        x_y = np.where(x_y_one_hot==1)[1] # (token_x, token_y)
        x_y = torch.from_numpy(x_y)
    else :
        x_y = torch.where(x_y_one_hot==1)[1] # (token_x, token_y)
    
    if tokenizer is None : return x_y # (token_x, token_y)https://chatgpt.com/c/969b97f5-fccc-4876-9638-98c4bbdb6e58
    return tokenizer.decode(x_y) # "x y"
    
########################################################################################
########################################################################################

def complete_X(X, d, normalize=False, seed=None):
    """
    X : (N, d_in)
    """
    N, d_in = X.shape 
    if seed is not None:
        # Save the current state
        torch_state = torch.get_rng_state()
        torch.manual_seed(seed)

    if d_in > d :
        #new_X = X[:,:d] # (N, d)
        indices_to_keep = torch.randperm(d_in)[:d] # (d,)
        indices_to_keep = indices_to_keep.sort(descending=False).values # keep the indices oder
        new_X = X[:,indices_to_keep] # (N, d)
    elif d_in < d :
        X_noise = torch.randn(N, d - d_in) # (N, d - d_in)
        new_X = torch.cat((X, X_noise), dim=1) # (N, d)
    else :
        new_X = X + 0 # (N, d)

    if normalize :
        mean_X = new_X.mean(dim=0, keepdim=True) # (1, d)
        std_X = new_X.std(dim=0, keepdim=True) # (1, d)
        new_X = (new_X-mean_X) / std_X # (N, d)

    # Restore the previous state
    if seed is not None: torch.set_rng_state(torch_state)

    return new_X

########################################################################################
########################################################################################

def replace_random_elements(y, p, C, ensure_different=True, seed=None):
    """
    Replace a proportion p of the elements in tensor y with random elements.

    Args:
        y (torch.Tensor): The input tensor with values in the range {0, ..., C-1}.
        p (float): The proportion of elements to replace (0 <= p <= 1).
        C (int): The number of classes (values range from 0 to C-1).
        ensure_different (bool): If True, ensure that the new elements are different
                                 from the original elements. Default is True.

    Returns:
        torch.Tensor: The modified tensor with a proportion p of its elements replaced
                      by random elements from the same range.
    """
    if p==0: return y
    y = y + 0
    N = y.size(0)  # Get the size of the tensor
    num_elements_to_replace = int(N * p)  # Calculate the number of elements to replace

    if seed is not None:
        # Save the current state
        torch_state = torch.get_rng_state()
        torch.manual_seed(seed)

    # Randomly choose indices to replace
    indices_to_replace = torch.randperm(N)[:num_elements_to_replace]

    # Create a new tensor with random values in the range {0, ..., C-1}
    new_values = torch.randint(0, C, (num_elements_to_replace,))

    if ensure_different:
        # Ensure the new values are different from the current values
        for i in range(num_elements_to_replace):
            while new_values[i] == y[indices_to_replace[i]]:
                new_values[i] = torch.randint(0, C, (1,)).item()

    # Replace the selected elements in y with the new values
    y[indices_to_replace] = new_values.to(y.device)

    # Restore the previous state
    if seed is not None: torch.set_rng_state(torch_state)

    return y

########################################################################################
########################################################################################

def create_single_data_loader(X, y, batch_size=None, verbose=True, **kwarg):
    dataset = TensorDataset(X, y)
    N = len(X)
    batch_size = N if batch_size is None else min(batch_size, N)
    dataloader = DataLoader(dataset, batch_size=batch_size, **kwarg)
    if verbose : print(f"data size = {N}, loader size = {len(dataloader)}")
    return dataloader

########################################################################################
########################################################################################

def create_data_loader(X_train, y_train, X_test, y_test, batch_size=None, eval_batch_size=None, verbose=True):
    N_train, N_test = len(X_train), len(X_test)
    train_set = TensorDataset(X_train, y_train)
    test_set = TensorDataset(X_test, y_test)

    batch_size = N_train if batch_size is None else min(batch_size, N_train)
    eval_batch_size_train = N_train if eval_batch_size is None else min(eval_batch_size, N_train)
    eval_batch_size_test = N_test if eval_batch_size is None else min(eval_batch_size, N_test)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
    train_loader_for_eval = DataLoader(train_set, batch_size=eval_batch_size_train, shuffle=False, drop_last=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=eval_batch_size_test, shuffle=False, drop_last=False, num_workers=0)

    if verbose : 
        print(f"Data size : train = {N_train}, test = {N_test}")
        print(f"Loader size : train = {len(train_loader)}, train for val = {len(train_loader_for_eval)}, test = {len(test_loader)}")
    return train_loader, train_loader_for_eval, test_loader

########################################################################################
########################################################################################

def custom_train_test_split(X, y, r_train=0.4, random_state=None, train_class_proportions=None):
    if random_state is not None:
        np_state = np.random.get_state()
        np.random.seed(random_state)
    
    # Determine the unique classes and their counts
    classes, counts = np.unique(y, return_counts=True)
    C = len(classes)
    N = len(y)
    
    # Find the nearest multiple of C for N_train
    target_train_size = round(N * r_train)
    N_train = (target_train_size // C) * C  # Find the largest multiple of C less than or equal to target
    if N_train == 0:
        N_train = C  # Ensure at least one sample per class if r_train is very small
    
    # Default to uniform distribution if no specific class proportions are provided
    if train_class_proportions is None:
        train_class_proportions = [1 / C] * C
    else:
        # Normalize provided class proportions to ensure they sum to 1
        train_class_proportions = np.array(train_class_proportions) / sum(train_class_proportions)
    
    # Calculate the number of training samples per class based on the specified proportions
    train_counts = (N_train * train_class_proportions).astype(int)

    # Split indices by class
    train_indices = []
    test_indices = []

    for c, train_count in zip(classes, train_counts):
        cls_indices = np.where(y == c)[0]
        np.random.shuffle(cls_indices)
        
        # Use as many samples as possible if a class has fewer samples than needed
        train_indices.extend(cls_indices[:min(train_count, len(cls_indices))])
        test_indices.extend(cls_indices[min(train_count, len(cls_indices)):])

    # Extract training and test samples based on the indices
    X_train, y_train = X[train_indices], y[train_indices]
    X_test, y_test = X[test_indices], y[test_indices]

    if random_state is not None:
        np.random.set_state(np_state)
        
    return X_train, X_test, y_train, y_test, train_indices, test_indices

########################################################################################
########################################################################################

def perfect_balance_train_test_split(X, y, r_train:float, random_state=None):
    if random_state is not None:
        np_state = np.random.get_state()
        np.random.seed(random_state)
    
    # Determine the unique classes and their counts
    classes, counts = np.unique(y, return_counts=True)
    C = len(classes)
    N = len(y)
    
    # Find the nearest multiple of C for N_train
    target_train_size = round(N * r_train)
    N_train = (target_train_size // C) * C  # Find the largest multiple of C less than or equal to target
    if N_train == 0:
        N_train = C  # Ensure at least one sample per class if r_train is very small
      
    # Split indices by class
    train_indices = []
    test_indices = []
    
    for c in classes:
        cls_indices = np.where(y == c)[0]
        np.random.shuffle(cls_indices)
        
        # Determine the number of training samples per class
        num_train_samples_per_class = N_train // C
        
        train_indices.extend(cls_indices[:min(num_train_samples_per_class, len(cls_indices))])
        test_indices.extend(cls_indices[min(num_train_samples_per_class, len(cls_indices)):])
    
    # Extract training and test samples based on the indices
    X_train, y_train = X[train_indices], y[train_indices]
    X_test, y_test = X[test_indices], y[test_indices]
    
    if random_state is not None:
        np.random.set_state(np_state)

    return X_train, X_test, y_train, y_test, train_indices, test_indices

########################################################################################
########################################################################################

def split_and_create_data_loader(
    X, y, r_train:float, batch_size=None, eval_batch_size=None, 
    random_state=42, stratify=None, 
    balance=False, train_class_proportions=None,
    verbose=True):
    assert 0 < r_train < 1
    if train_class_proportions :
        X_train, X_test, y_train, y_test, train_indices, test_indices = custom_train_test_split(X, y, r_train=r_train, random_state=random_state, train_class_proportions=train_class_proportions)
    elif balance:
        X_train, X_test, y_train, y_test, train_indices, test_indices = perfect_balance_train_test_split(X, y, r_train=r_train, random_state=random_state)
    else :
        
        #X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=r_train, random_state=random_state, stratify=stratify)
        indices = np.arange(len(X))
        train_indices, test_indices = train_test_split(indices, train_size=r_train, random_state=random_state, stratify=stratify)
        X_train, X_test, y_train, y_test = X[train_indices], X[test_indices], y[train_indices], y[test_indices]

    # if verbose : 
    #     print(f"Data size : train = {len(X_train)}, test = {len(X_test)}")
    
    return create_data_loader(X_train, y_train, X_test, y_test, batch_size, eval_batch_size, verbose=verbose), train_indices, test_indices

########################################################################################
########################################################################################

if __name__ == "__main__":

    d, C = 5, 3
    N = 10**2
    X = torch.randn(size=(N, d)) # (N, d)
    y = torch.randn(size=(N, C)) # (N, C)

    r_train=0.9
    data_seed=42 * 1

    batch_size=2**4
    eval_batch_size=2**4

    (train_loader, train_loader_for_eval, test_loader), train_indices, test_indices = split_and_create_data_loader(
        X, y, r_train=r_train, batch_size=batch_size, eval_batch_size=eval_batch_size, random_state=data_seed, balance=False)

    for batch_x, batch_y in train_loader:
        print(batch_x.size(), batch_y.size())
        break