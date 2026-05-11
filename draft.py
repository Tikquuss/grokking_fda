import itertools
import math
import os
import sys
import random

import torch
from torch import Tensor, LongTensor
from torch.utils.data import TensorDataset, DataLoader, Dataset
import torch.nn.functional as F

import numpy as np
from typing import Tuple, List, Dict, Any, Union, Optional
from tqdm import tqdm

from sympy.combinatorics.permutations import Permutation
from mod import Mod

import blobfile as bf

from data.utils import modular_division_1, modular_division_2, modular_division_2

DEFAULT_DATA_DIR = "data"

VALID_OPERATORS = {
    "+": "addition",
    "-": "subtraction",
    "*": "muliplication",
    "/standard": "division",
    "/non_standard": "division",
    # "**2+": "squarepoly",
    # "**3+": "cubepoly",
    # "x**2+y**2_mod_97": "quad1",
    # "x**2+y**2+x*y_mod_97": "quad2",
    # "x**2+y**2+x*y+x_mod_97": "quad3",
    # "x**3+x*y_mod_97": "cube1",
    # "x**3+x*y**2+y_mod_97": "cube2",
    # "(x._value//y)if(y._value%2==1)else(x-y)_mod_97": "mix1",
    "S_m_xy": "S_m_xy",
    "S_m_xyx-1": "S_m_xyx-1",
    "S_m_xyx": "S_m_xyx",
    # "+*": "even-addition_odd-multiplication",
    # "+-": "even-addition_odd-subtraction",
    # "sort": "sort",
    # "reverse": "reverse",
    # "copy": "copy",
}

EOS_TOKEN = "<|eos|>"
EQ_TOKEN = "="

class ArithmeticTokenizer:
    """Stores the list of token text to token id mappings and converts between them"""

    token_file = "tokens.txt"

    def __init__(self, tokens, data_dir=DEFAULT_DATA_DIR) -> None:
        # tokens file
        self.token_file = bf.join(data_dir, self.token_file)
        # list of tokens
        self.itos = tokens
        # tokens to ids
        self.stoi: Dict[str, int] = dict([(s, i) for i, s in enumerate(self.itos)])

    def _encode(self, s: str) -> Tensor:
        return LongTensor([self.stoi[t] for t in s.split(" ")])

    def encode(self, obj: Union[str, List]) -> Tensor:
        """
        Convert a string of text into a rank-1 tensor of token ids
        or convert a list of strings of text into a rank-2 tensor of token ids

        :param obj: the string or list of strings to convert
        :returns: a tensor of the token ids
        """
        if isinstance(obj, str):
            return self._encode(obj)
        elif isinstance(obj, list):
            return torch.stack([self._encode(s) for s in obj], dim=0)
        else:
            raise NotImplementedError

    def decode(self, tensor: Tensor, with_brackets: bool = False) -> str:
        """
        Convert a tensor of token ids into a string of text

        :param tensor: a tensor of the token ids
        :param with_brackets: if true, the returned string will include <> brackets
                              around the text corresponding to each token.
        :returns: string of these tokens.
        """
        indices = tensor.long()
        if with_brackets:
            l = "<"
            r = ">"
        else:
            l = ""
            r = ""
        tokens = [l + self.itos[i] + r for i in indices]
        return " ".join(tokens)

    def __len__(self) -> int:
        """
        :returns: the number of tokens in this vocabulary
        """
        return len(self.itos)

def create_data_files(data_dir: str = DEFAULT_DATA_DIR):
    ArithmeticTokenizer.create_token_file(data_dir)
    ArithmeticDataset.create_dataset_files(data_dir)

class ArithmeticDataset:
    """A Dataset of arithmetic equations"""

    def __init__(self, name, data: Union[Tensor, List[str]], train, tokens, data_dir) -> None:
        """
        :param data: A list of equations strings. Each equation must have an '=' in it.
        """
        self.tokenizer = ArithmeticTokenizer(tokens=tokens, data_dir=data_dir)
        self.name = name
        self.train = train
        if isinstance(data, list):
            data = self.tokenizer.encode(data)

        self.data = TensorDataset(data[:,:-1], data[:,1:])

    @classmethod
    def splits(
        cls,
        dataset_name: str,
        equations: List,
        tokens: List,
        train_pct: float,
        data_dir: str = DEFAULT_DATA_DIR,
    ):
        """
        Creates training and validation datasets

        :param train_pct: percentage of total equations used for training data
        :param operator: The arithmetic operator for this dataset e.g. '+', '-', '*', '/', 'sort'
        :param operand_length: for list based datasets the length of the lists
        :returns: (train_dataset, validation_dataset)
        """

        assert (0 < train_pct) and (train_pct <= 100)
        base_length = len(equations)
        train_rows, _ = cls.calc_split_len(train_pct, base_length)
        train_ds = cls(dataset_name, equations[:train_rows], train=True, tokens=tokens, data_dir=data_dir)
        if train_rows == base_length : # train_pct close to 100%
            train_rows -= 1 # pick the last example just to avoid error 
        val_ds = cls(dataset_name, equations[train_rows:], train=False, tokens=tokens, data_dir=data_dir)

        return train_ds, val_ds

    @classmethod
    def calc_split_len(cls, train_pct, ds_len):
        train_rows = round(ds_len * (train_pct / 100.0))
        val_rows = ds_len - train_rows
        return train_rows, val_rows

    def __len__(self) -> int:
        """
        :returns: total number of equations in this dataset
        """
        return len(self.data)

    def get_loader(self, batch_size, *args, **kwargs):
        return DataLoader(self.data, batch_size=min(batch_size, len(self.data)), *args, **kwargs)

    def calculate_batchsize(self, batchsize_hint: int = 0) -> int:
        """
        Calculates which batch size to use

        :param ds_size: the number of equations in the dataset
        :param batchsize_hint: * 0 means we use a default batchsize
                               * -1 means the entire dataset
                               * float between 0 and 1 means each batch is
                                 that fraction of the DS
                               * int > 1 means that specific batch size
        :returns: the actual batchsize to use
        """
        ds_size = len(self.data)
        if batchsize_hint == -1:
            return ds_size
        elif batchsize_hint == 0:
            return min(512, math.ceil(ds_size / 2.0))
        elif (batchsize_hint > 0) and (batchsize_hint < 1):
            return math.ceil(ds_size * batchsize_hint)
        elif batchsize_hint > 1:
            return min(batchsize_hint, ds_size)
        else:
            raise ValueError("batchsize_hint must be >= -1")


def render(operand, join_str=""):
    if (
        isinstance(operand, list)
        or isinstance(operand, tuple)
        or isinstance(operand, np.ndarray)
    ):
        return join_str.join(map(render, operand))
    elif isinstance(operand, Permutation):
        return join_str.join(map(str, operand.array_form))
    elif isinstance(operand, Mod):
        return str(operand._value)
    else:
        return str(operand)


class EQUATIONS:

    """A Dataset of arithmetic equations"""

    VALID_OPERATORS = VALID_OPERATORS

    @classmethod
    def get_equations_and_tokens(cls, operators: List,
                 p:int=97, q:int=97, m:int=5, is_symmetric:bool=False,
                 noise_level:float=0.0, shuffle:bool=True, seed=0,
                 operand_length: Optional[int] = None) -> None:
        """
        :param : TODO
        """
        tokens, equations, dataset_name = [], [], []

        for operator in operators :
            assert operator in cls.VALID_OPERATORS.keys()

            dataset_name_i = cls.get_dsname(operator, operand_length)
            operator_i, noise_level_i = cls._get_operator_and_noise_level(operator)

            if operator_i not in ["sort", "reverse", "copy"]:
                tokens_i, equations_i = cls._make_binary_operation_data(operator_i, p, q, m, is_symmetric)
            else:
                operands_i=None # TODO
                tokens_i, equations_i = cls._make_unary_operation_data(operator_i, operands=operands_i)

            tokens.extend(tokens_i)
            equations.extend(equations_i)
            dataset_name.append(dataset_name_i)

        dataset_name = " & ".join(dataset_name)

        #tokens = list(set(tokens))
        # ordered set?
        tokens = list(dict.fromkeys(tokens))
        tokens += operators + [EQ_TOKEN, EOS_TOKEN] # operators (+, ...), "<|eos|>" and "="

        rng = np.random.RandomState(seed=seed)
        if shuffle: rng.shuffle(equations)
        equations = cls._add_noise(equations, rng, noise_level)
        equations = [EOS_TOKEN + " " + eq + " " + EOS_TOKEN for eq in equations]

        return tokens, equations, dataset_name

    @classmethod
    def _get_operator_and_noise_level(cls, operator):
        if "_noisy" in operator:
            operator, noise_level = operator.split("_noisy_")
            return operator, int(noise_level)
        else:
            return operator, 0

    @classmethod
    def get_dsname(cls, operator, operand_length) -> str:
        operator, noise_level = cls._get_operator_and_noise_level(operator)
        ds_name = cls.VALID_OPERATORS[operator]
        if operand_length is not None:
            ds_name += f"_length-{operand_length}"
        if noise_level > 0:
            ds_name += f"_noise-{noise_level}"
        return ds_name

    @classmethod
    def get_file_path(cls, operator, operand_length=None, data_dir=DEFAULT_DATA_DIR):
        ds_name = cls.get_dsname(operator, operand_length)
        ds_file = bf.join(data_dir, f"{ds_name}_data.txt")
        return ds_file, ds_name

    @classmethod
    def _make_lists(cls, nums, sizes=[2, 3]):
        lists: dict = {}
        for size in sizes:
            lists[size] = torch.tensor(
                list(itertools.permutations(nums, r=size)),
                dtype=torch.int,
            )
        return lists

    @classmethod
    def _add_noise(cls, equations:List, rng, noise_level:float) -> List[str]:

        if noise_level > 0:
            random_answer_eqns = rng.choice(equations, size=noise_level)
            random_answers = [
                random_eq.split(" = ")[1] for random_eq in random_answer_eqns
            ]
            for i in range(noise_level):
                equations[i] = equations[i].split(" = ")[0] + " = " + random_answers[i]

        return equations

    @classmethod
    def _make_binary_operation_data(cls, operator: str, p:int=97, q:int=97, m:int=5, is_symmetric:bool=False) -> List[str]:

        # Arithmetic (binary) operators
        if operator in ["+", "-", "*", "/standard", "/non_standard"] :
            tokens = [str(i) for i in range(max(p, q))]
            tokens = list(map(render, list(range(max(p, q))))) # numbers (0, ... max(p-1,q-1))
            min_y = 1 if operator in ["/standard", "/non_standard"] else 0
            pairs = [(i,j) for i in range(p) for j in range(max(i, min_y)if is_symmetric else min_y, p)]
            ################ MODIF
            pairs = [(i,j,k) for i in range(p) for j in range(max(i, min_y) if is_symmetric else min_y, p) for k in range(p)]

            if operator in ["+", "-", "*"] :
                #z = eval(f"({x} {operator} {y}) % {q}")
                #eq = " ".join(map(render, [x, operator, y, "=", z]))
                ################ MODIF
                equations = [str(x) + f' {operator} ' + str(y) + f' {operator} ' + str(z) + ' = ' + str(eval(f"({x} {operator} {y}) % {q}")) for x, y, z in pairs]
            
            if operator == "/standard":
                equations = [str(x) + f' {operator} ' + str(y) + ' = ' + str(modular_division_2(x, y, p, q)) for x, y in pairs]
                #equations = [str(x) + f' {operator} ' + str(y) + ' = ' + str(modular_division_3(x, y, p, q)) for x, y in pairs]
  
            if operator == "/non_standard":
                equations = []
                for x, y in pairs :
                    x_, y_, z_ = modular_division_1(x, y, p, q)
                    equations.append(str(x_) + f' {operator} ' + str(y_) + ' = ' + str(z_))

        #"S_m_conj": "S_m_conj","S_m_aba": "S_m_aba",
        if "S_m" in operator :
            tokens = list(map(render, itertools.permutations(range(m)))) # S_m
            # To avoid confusion with integers
            tokens = [f"({render(perm)})" for perm in tokens]

            if operator == "S_m_xy":
                operands = list(range(m))
                elems = map(np.array, itertools.permutations(operands))
                tuples = itertools.product(elems, repeat=2)
            elif operator in ["S_m_xyx-1", "S_m_xyx"]:
                operands = list(range(m))
                elems = map(Permutation, itertools.permutations(operands))
                tuples = itertools.product(elems, repeat=2)

            equations = []
            for x, y in tuples:
                if operator == "S_m_xy": z = y[x]
                elif operator == "S_m_xyx-1": z = x * y * (x.__invert__())
                elif operator == "S_m_xyx": z = x * y * x
                #equations.append(" ".join(map(render, [x, operator, y, "=", z])))
                # To avoid confusion with integers
                equations.append(" ".join([f"({render(x)})", operator, f"({render(y)})", "=", f"({render(z)})"]))

        # if "_mod_" in operator:
        #     modulo = int(operator.split("_mod_")[-1])
        #     elems = [Mod(i, modulo) for i in range(modulo)]
        #     tuples = itertools.product(elems, repeat=2)

        # equations = []
        # for x, y in tuples:
        #     if operator == "+*":
        #         if x % 2 == 0:
        #             z = (x + y) % q
        #         else:
        #             z = (x * y) % q
        #     elif operator == "+-":
        #         if x % 2 == 0:
        #             z = (x + y) % q
        #         else:
        #             z = (x - y) % q
        #     elif "_mod_" in operator:
        #         expression = operator.split("_mod_")[0]
        #         function = eval(f"lambda x, y: ({expression})")
        #         c = function(x, y)
        #     else:
        #         z = eval(f"({x} {operator} {y}) % {q}")
        #     equations.append(" ".join(map(render, [x, operator, y, "=", z])))

        return tokens, equations

    @staticmethod
    def _make_unary_operation_data(operator: str, operands: Tensor) -> List[str]:
        """
        :param operator: The unary operator to apply to each operand e.g. '+'
        :param operands: A tensor of operands
        :returns: list of equations"""
        num_examples = len(operands)

        if operator == "sort":
            rhs = torch.sort(operands, dim=1)[0]
        elif operator == "reverse":
            rhs = torch.flip(operands, dims=(1,))
        elif operator == "copy":
            rhs = operands
        else:
            raise Exception("unsupported operator")

        def func(L, R):
            L = map(str, L)
            R = map(str, R)
            return f"{operator} {' '.join(L)} = {' '.join(R)}"

        if num_examples < 1000000000:
            equations = [
                func(L, R)
                for L, R in tqdm(
                    zip(operands.tolist(), rhs.tolist()), total=num_examples
                )
            ]
        else:
            with ProcessPoolExecutor() as executor:
                equations = executor.map(func, tqdm(zip(operands, rhs), total=num_examples))

        tokens = None #TODO
        return tokens, equations

def split_equation_to_xy(dataset):

    # xyz = dataset.data.tensors[0] # (bs, eos a op b = c) 
    # X = torch.concat( (xyz[:,1,None], xyz[:,3,None]), dim=1) # ((bs, 1), (bs, 1)) = (bs, 2)
    # operators = xyz[:,2] # (bs,)
    # y = xyz[:,5] # (bs,)

    ################ MODIF
    xyz = dataset.data.tensors[0] # (bs, eos a op b op c = d) 
    X = torch.concat( (xyz[:,1,None], xyz[:,3,None], xyz[:,5,None]), dim=1) # ((bs, 1), (bs, 1)) = (bs, 2)
    operators = xyz[:,2] # (bs,)
    y = xyz[:,7] # (bs,)
    return X, y.to(dtype=torch.long), operators

def split_equation_to_text(dataset):
    # xyz = dataset.data.tensors[0] # (bs, eos a op b = c) 
    # X = xyz[:,:5] # (bs,) # (bs, 4)
    # operators = xyz[:,2] # (bs,)
    # y = xyz[:,5] # (bs,)
    ################ MODIF
    xyz = dataset.data.tensors[0] # (bs, eos a op b op c = d) 
    X = xyz[:,:7] # (bs,) # (bs, 6)
    operators = xyz[:,2] # (bs,)
    y = xyz[:,7] # (bs,)
    return X, y.to(dtype=torch.long), operators

def get_equations_and_tokens_Xy(r_train:float, operators: List, p:int=97, q:int=97, m:int=5, is_symmetric:bool=False, 
       noise_level:float=0.0, shuffle:bool=True, seed=0, operand_length: Optional[int] = None, do_one_hot:bool=False):

    tokens, equations, dataset_name = EQUATIONS.get_equations_and_tokens(
        operators=operators, p=p, q=q, m=m, is_symmetric=is_symmetric, noise_level=noise_level, 
        shuffle=shuffle, seed=seed, operand_length = operand_length)

    print(dataset_name)
    print(equations[:5])

    train_dataset, val_dataset = ArithmeticDataset.splits(
                dataset_name = dataset_name,
                equations = equations,
                tokens = tokens,
                train_pct = r_train
            )
    print("train size, val size : ", len(train_dataset), len(val_dataset))
    eq_token_index = train_dataset.tokenizer.stoi["="]
    vocab_size = len(train_dataset.tokenizer)
    # print(vocab_size, eq_token_index)
    tokenizer = train_dataset.tokenizer
    print(tokenizer.stoi)

    X_train, y_train, operators_train = split_equation_to_xy(train_dataset)
    X_test, y_test, operators_test = split_equation_to_xy(val_dataset)

    #n_tokens = max(X_train.max().item(), X_test.max().item())+1
    n_tokens = max(y_train.max().item(), y_test.max().item())+1
    print(f"Vocab size = {vocab_size}, All necessary tokens = {n_tokens}")

    if do_one_hot : 
        X_train = F.one_hot(X_train, num_classes=n_tokens).to(dtype=torch.float32)
        X_test = F.one_hot(X_test, num_classes=n_tokens).to(dtype=torch.float32)

    return X_train, y_train, X_test, y_test, tokenizer, n_tokens#, operators_train, operators_test

def get_equations_and_tokens_text(r_train:float, operators: List, p:int=97, q:int=97, m:int=5, is_symmetric:bool=False, 
       noise_level:float=0.0, shuffle:bool=True, seed=0, operand_length: Optional[int] = None):
       
    tokens, equations, dataset_name = EQUATIONS.get_equations_and_tokens(
        operators=operators, p=p, q=q, m=m, is_symmetric=is_symmetric, noise_level=noise_level, 
        shuffle=shuffle, seed=seed, operand_length = operand_length)

    print(dataset_name)
    print(equations[:5])

    train_dataset, val_dataset = ArithmeticDataset.splits(
                dataset_name = dataset_name,
                equations = equations,
                tokens = tokens,
                train_pct = r_train
            )
    print("train size, val size : ", len(train_dataset), len(val_dataset))
    eq_token_index = train_dataset.tokenizer.stoi["="]
    vocab_size = len(train_dataset.tokenizer)
    # print(vocab_size, eq_token_index)
    tokenizer = train_dataset.tokenizer
    print(tokenizer.stoi)

    X_train, y_train, operators_train = split_equation_to_text(train_dataset)
    X_test, y_test, operators_test = split_equation_to_text(val_dataset)

    n_tokens = max(y_train.max().item(), y_test.max().item())+1
    print(f"Vocab size = {vocab_size}, all necessary tokens = {n_tokens}")

    return X_train, y_train, X_test, y_test, tokenizer, n_tokens#, operators_train, operators_test

# if __name__ == "__main__":

#     p=3
#     q=3
#     pairs = [(i,j) for i in range(p) for j in range(1, p)]

#     eqs = []
#     for x, y in pairs:
#         # z1 = modular_division_2(x, y, p, q)
#         # z2 = modular_division_3(x, y, p, q)
#         # eqs.append( (x, y, z1) )
#         # print((x, y), z1, z2, z1==z2)

#         # z = x
#         # x_ = (y * z) % q
#         x_, y_, z_ = modular_division_1(x, y, p, q)
#         eqs.append( (x_, y_, z_) )
#         print((x, y), (x_, y_, z_))
        
#         print(x_, y_, z_, modular_division_2(x_, y_, p, q),  (y * z_) == (x%q) )

#     #print(eqs)

# if __name__ == "__main__":
#     # Tokenizer & Dataset test 
#     p, q = 2, 2
#     tokens = [str(i) for i in range(max(p, q))] + ['+', '=', '<|eos|>']
#     tokenizer = ArithmeticTokenizer(tokens=tokens)
#     print(tokenizer.itos)
#     print(tokenizer.stoi)
#     tokenizer.encode("0 1")

#     # Modular addition
#     equations = ['<|eos|> ' + str(i) + ' + ' + str(j) + ' = ' + str((i+j)%q) + ' <|eos|>'  for i in range(p) for j in range(p)]
#     print(equations)

#     train_dataset, val_dataset = ArithmeticDataset.splits(
#                 dataset_name = '+',
#                 equations = equations,
#                 tokens = tokens,
#                 train_pct = 50,
#                 data_dir = DEFAULT_DATA_DIR
#             )

#     print(train_dataset.data.tensors)

#     eq_token_index = train_dataset.tokenizer.stoi["="]
#     vocab_size = len(train_dataset.tokenizer)

#     print(equations[:10])
#     print(vocab_size, eq_token_index)

#     #batch_size=train_dataset.calculate_batchsize(batchsize_hint=-1)
#     batch_size=train_dataset.calculate_batchsize(batchsize_hint=512)
#     eval_batch_size=val_dataset.calculate_batchsize(batchsize_hint=-1)

#     train_loader = train_dataset.get_loader(batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
#     train_loader_for_eval = train_dataset.get_loader(batch_size=eval_batch_size, shuffle=False, drop_last=False, num_workers=0)
#     test_loader = train_dataset.get_loader(batch_size=eval_batch_size, shuffle=False, drop_last=False, num_workers=0)

#     for batch_x, batch_y in train_loader :
#         print(batch_x, batch_y)


if __name__ == "__main__":

    p=4
    q=p
    #q=2*(p-1)
    m=2
    r_train=100 # 40

    ## Data
    operators = []

    # Modular arithmetic
    operators.append("+")
    # Permutations
    #operators.append("S_m_xy") # S_m
    
    #X_train, y_train, X_test, y_test, tokenizer, n_tokens = get_equations_and_tokens_Xy(r_train, operators, p=p, q=q, m=m, do_one_hot=False)
    X_train, y_train, X_test, y_test, tokenizer, n_tokens = get_equations_and_tokens_text(r_train, operators, p=p, q=q, m=m)

    print(X_train, y_train)
    #print(X_test, y_test)





def rank_data_experiments(
    X, y, # Data
    n_component, # For PCA
    P, # Number of trials,
    M, # Number of models per trials
    S, # Number of chunk
    exp_dir, fileName,
    ## Training
    device,
    learning_rate,
    weight_decay,
    n_epochs,
    chunk_seed,
    ## Data
    batch_size,
    eval_batch_size,
    ) :

    N = X.shape[0]
    assert N//S >= 2

    ########
    frequencies = np.zeros((N, P), dtype=int) # (N, P)
    correct_steps_test = np.zeros((N, P), dtype=int) # (N, P)
    

    for p in range(P):
        # print(f"P {p+1}/{P}")

        # data_indices = torch.arange(N) # deterministic
        rng = None if chunk_seed is None else torch.Generator().manual_seed(chunk_seed + p)
        data_indices = torch.randperm(N, generator=rng)

        # # Split x into S equal-sized chunks chunks
        # assert N % S == 0, "N must be divisible by S for equal-sized chunks"
        # chunks = torch.chunk(data_indices, S)

        # Split x into S chunks, some chunks may be larger by 1 element
        chunk_sizes = [(N // S) + 1 if i < N % S else N // S for i in range(S)]
        chunks = torch.split(data_indices, chunk_sizes)

        for i, current_chunk in enumerate(chunks):
            # print(f"P {p+1}/{P}, S {i+1}/{S}")

            exp_dir_tmp=f"{exp_dir}/p={p}_chunk={i}"

            #remaining_chunks = torch.cat([chunk for j, chunk in enumerate(chunks) if j!=i], dim=0)
            remaining_chunks = torch.cat(chunks[:i] + chunks[i+1:], dim=0)

            X_train, y_train = X[remaining_chunks], y[remaining_chunks] # (N_train, *), (N_train,)
            X_test, y_test = X[current_chunk], y[current_chunk] # (N_test, *), (N_test,)
            # train_loader, train_loader_for_eval, test_loader = create_data_loader(X_train, y_train, X_test, y_test, batch_size=batch_size, eval_batch_size=eval_batch_size, verbose=False)
  
            print(f"P {p+1}/{P}, S {i+1}/{S}")
            all_models, all_models_per_step, all_statistics = get_all_checkpoints_per_trials(M, lambda m:f"m={m}", exp_dir_tmp, fileName, 
                                                                                             selected_steps=None, best_metric="accuracy", min_acc=0.05, max_acc=0.80, verbose=False)
            
            # # Train M models on (X_train, y_train)
            # all_models = []
            # for m in range(M):
            #     print(f"P {p+1}/{P}, S {i+1}/{S}, M {m+1}/{M}")
            #     exp_name = f"m={m}"

            #     train_loader, train_loader_for_eval, test_loader = create_data_loader(X_train, y_train, X_test, y_test, batch_size=batch_size, eval_batch_size=eval_batch_size, verbose=False)

            #     ### Instantiate the model
            #     if "mlp" in fileName:
            #         widths = [input_dim, input_dim//2, input_dim//2, input_dim//4, n_classes]
            #         model = MLP(widths, activation=nn.ReLU, init_scale=init_scale, dropout=0.0).to(device)
            #     elif "cnn" in fileName:
            #         model = BigCNN(in_channels, n_classes=n_classes).to(device)
            #     elif "vgg" in fileName:
            #         model = VGG(fileName, in_channels, n_classes=n_classes).to(device)
            #     elif "resnet" in fileName:
            #         model = ResNet18(in_channels, n_classes=n_classes).to(device)
            #     #print(model)

            #     # Optimizer
            #     #optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.98), eps=1e-08)
            #     optimizer = optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay, momentum=0.9)

            #     #scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

            #     # Loss
            #     criterion = nn.CrossEntropyLoss(reduction = "mean").to(device)
            #     #criterion = SquareOrAlbsoluteLossClassification(squared_loss=True, reduction="mean", apply_softmax=False)

            #     ## Train
            #     n_steps = n_epochs * len(train_loader)
            #     all_steps, train_accs, train_losses, test_accs, test_losses, correct_steps_train, correct_steps_test, _ = train(
            #         model, train_loader, train_loader_for_eval, test_loader, criterion, optimizer, device, n_steps,
            #         get_loss, eval_model,
            #         fileName, dpf=f"{exp_dir_tmp}/{exp_name}",
            #         eval_first=10**0,
            #         eval_period=10**2 * 5,
            #         print_step=n_steps+1,
            #         put_model_in_dic_step=n_steps+1,
            #         save_step=n_steps+1,
            #         tolerance=10**3,
            #         tol_acc=1.0 * 2,
            #         verbose=False,
            #     )

            #     all_models.append(model)

            #     ##########################################################################################################################
            #     ##########################################################################################################################
            #     rows, cols = 1, 1
            #     figsize = (6, 4)
            #     fig = plt.figure(figsize=(cols * figsize[0], rows * figsize[1]))
            #     ax = fig.add_subplot(rows, cols, 1)
            #     plot_loss_accs(ax, all_steps, train_losses, train_accs, test_losses, test_accs, linewidth_1=2.5, linewidth_2=2.5, plot_times=False, log=False)
            #     # Adjust layout at the end
            #     fig.tight_layout()
            #     # Adjust spacing manually if needed (left, bottom, right, top, wspace between subplots, hspace between subplots)
            #     plt.subplots_adjust(left=0.025, bottom=None, right=0.95, top=None, wspace=0.20, hspace=None)
            #     #
            #     plt.savefig(f"{exp_dir_tmp}/{exp_name}/{fileName}" + '.pdf', dpi=300, bbox_inches='tight', format='pdf')
            #     #plt.show()
            #     plt.close()
            #     ##########################################################################################################################
            #     ##########################################################################################################################

            # Compute the feature frequency on (X_test, y_test)
            all_data_feature_count = get_feature_count(X_test, y_test, batch_size, all_models, device, n_component=n_component, exp_dir=None) # (N_train,)

            frequencies[current_chunk, p] = all_data_feature_count # (N_train,)

    return frequencies # (N, P)






















