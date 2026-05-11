"""
How to use?

python compute_C.py --n 2 --p 2 --filePath ./structure_tensors --bf --verbose
"""

import csv
import json
import torch
import itertools
from tqdm import tqdm
import os
import argparse
from pprint import pprint

import random
from tqdm import tqdm

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from FDA.utils import is_associative_algebra, is_commutative_algebra, is_unital_algebra

###################################################################################
###################################################################################

PRINCIPAL_CATEGORIES = [
    "a_c_u", 
    "a_c_nu",
    "a_nc_u",
    "na_c_u",
    "a_nc_nu",
    "na_c_nu",
    "na_nc_u",
    "na_nc_nu",
]

COLUMNS = [
    'C', 
    'lambda_coords',
    'a', 'c', 'u', 'a_c', 'a_u', 'c_u', 
] + PRINCIPAL_CATEGORIES


###################################################################################
###################################################################################

def store_metadata(n, p, metadata, filePath):
    fileName=f'algebras_n={n}_p={p}_metadata.json'
    with open(os.path.join(filePath, fileName), 'w') as f:
        json.dump(metadata, f)

def retrieve_metadata(n, p, filePath):
    fileName=f'algebras_n={n}_p={p}_metadata.json'
    with open(os.path.join(filePath, fileName), 'r') as f:
        metadata = json.load(f)
    return metadata

###################################################################################
###################################################################################

def compute_and_store_C_old(n, p, filePath, brute_force = False, verbose=False) :
    os.makedirs(filePath, exist_ok=True)
    with open(os.path.join(filePath, f'algebras_n={n}_p={p}.csv'), 'w', newline='') as csvfile:
        fieldnames = ['C', 'associative', 'commutative', 'unital', 'lambda_coords']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        N = p**(n**3)
        a, c, u = 0, 0, 0
        a_c, a_u, c_u = 0, 0, 0
        a_c_u = 0
        for C in tqdm(itertools.product(range(p), repeat=n*n*n), total=N):
            C_tensor = torch.tensor(C).reshape(n, n, n)
            associative = is_associative_algebra(C_tensor, p, brute_force)
            commutative = is_commutative_algebra(C_tensor, p, brute_force)
            unital, lambda_coords = is_unital_algebra(C_tensor, True, p, brute_force)
            if lambda_coords is not None : lambda_coords = lambda_coords.tolist()

            row =  {
                'C': ' '.join(map(str, C)),  # Simple space-separated format for flat list
                'associative': associative,
                'commutative': commutative,
                'unital': unital,
                'lambda_coords': json.dumps(lambda_coords)  # JSON encoding for complex data
            }
            writer.writerow(row)

            a+=int(associative)
            c+=int(commutative)
            u+=int(unital)
            a_c+=int(associative and commutative)
            a_u+=int(associative and unital)
            c_u+=int(commutative and unital)
            a_c_u+=int(associative and commutative and unital)
            
        metadata = {
            'N':N, 
            'associative': [a, 100*a/N], 
            'commutative': [c, 100*c/N], 
            'unital': [u, 100*u/N], 
            'associative_commutative': [a_c, 100*a_c/N], 
            'associative_unital': [a_u, 100*a_u/N], 
            'commutative_unital': [c_u, 100*c_u/N], 
            'associative_commutative_unital': [a_c_u, 100*a_c_u/N], 
        }
        if verbose:
            print("\n")
            print(json.dumps(metadata, indent=4))
        store_metadata(n, p, metadata, filePath)


def create_row(C, associative, commutative, unital, lambda_coords):
    return {
        'C': ' '.join(map(str, C)),  # Simple space-separated format for flat list
        'lambda_coords': json.dumps(lambda_coords),  # JSON encoding for complex data
                
        'a': int(associative),
        'c': int(commutative),
        'u': int(unital),
        'a_c': int(associative and commutative),
        'a_u': int(associative and unital),
        'c_u': int(commutative and unital),

        'a_c_u': int(associative and commutative and unital),
        'a_c_nu': int(associative and commutative and not unital),
        'a_nc_u': int(associative and not commutative and unital),
        'na_c_u': int(not associative and commutative and unital),
        'a_nc_nu': int(associative and not commutative and not unital),
        'na_c_nu': int(not associative and commutative and not unital),
        'na_nc_u': int(not associative and not commutative and unital),
        'na_nc_nu': int(not associative and not commutative and not unital)
    }

def compute_and_store_C(n, p, filePath, brute_force = False, verbose=False) :
    os.makedirs(filePath, exist_ok=True)
    with open(os.path.join(filePath, f'algebras_n={n}_p={p}.csv'), 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=COLUMNS)
        writer.writeheader()

        N = p**(n**3)

        """
        We count:
        a = associative (regardless of commutative or unital)
        c = commutative (regardless of associative or unital)
        u = unital (regardless of associative or commutative)
        a_c = associative and commutative (regardless of unital)
        a_u = associative and unital (regardless of commutative)
        c_u = commutative and unital (regardless of associative)
        """
        a, c, u = 0, 0, 0
        a_c, a_u, c_u = 0, 0, 0

        """
        We also count the 2^3 = 8 principal categories:
        a_c_u : associative, commutative, unital
        a_c_nu : associative, commutative, not unital
        etc...
        """
        a_c_u = 0
        a_c_nu, a_nc_u, na_c_u = 0, 0, 0
        a_nc_nu, na_c_nu, na_nc_u = 0, 0, 0
        na_nc_nu = 0

        for C in tqdm(itertools.product(range(p), repeat=n*n*n), total=N):
            C_tensor = torch.tensor(C).reshape(n, n, n)
            associative = is_associative_algebra(C_tensor, p, brute_force)
            commutative = is_commutative_algebra(C_tensor, p, brute_force)
            unital, lambda_coords = is_unital_algebra(C_tensor, True, p, brute_force)
            if lambda_coords is not None : lambda_coords = lambda_coords.tolist()
            row = create_row(C, associative, commutative, unital, lambda_coords)
            writer.writerow(row)
            
            a+=row['a']
            c+=row['c']
            u+=row['u']
            a_c+=row['a_c']
            a_u+=row['a_u']
            c_u+=row['c_u']
            a_c_u += row['a_c_u']
            a_c_nu += row['a_c_nu']
            a_nc_u += row['a_nc_u']
            na_c_u += row['na_c_u']
            a_nc_nu += row['a_nc_nu']
            na_c_nu += row['na_c_nu']
            na_nc_u += row['na_nc_u']
            na_nc_nu += row['na_nc_nu']

        metadata = {
            'N':N, 

            'a': [a, 100*a/N], 
            'c': [c, 100*c/N], 
            'u': [u, 100*u/N], 
            'a_c': [a_c, 100*a_c/N], 
            'a_u': [a_u, 100*a_u/N], 
            'c_u': [c_u, 100*c_u/N], 

            'a_c_u': [a_c_u, 100*a_c_u/N], 
            'a_c_nu': [a_c_nu, 100*a_c_nu/N], 
            'a_nc_u': [a_nc_u, 100*a_nc_u/N],
            'na_c_u': [na_c_u, 100*na_c_u/N],
            'a_nc_nu': [a_nc_nu, 100*a_nc_nu/N],
            'na_c_nu': [na_c_nu, 100*na_c_nu/N],
            'na_nc_u': [na_nc_u, 100*na_nc_u/N],
            'na_nc_nu': [na_nc_nu, 100*na_nc_nu/N]
        }
        if verbose:
            print("\n")
            #print(json.dumps(metadata, indent=4))
            pprint(metadata, indent=1, width=80, compact=True)
            # print('\n')
            # print_principal_categories(metadata, multiline=True)
        store_metadata(n, p, metadata, filePath)

###################################################################################
###################################################################################

def retrieve_C_old(n, p, filePath) :
    with open(os.path.join(filePath, f'algebras_n={n}_p={p}.csv'), 'r') as csvfile:
        reader = csv.DictReader(csvfile)
        for row_raw in reader:
            C = list(map(float, row_raw['C'].split()))  # Assuming flat structure
            row =  {
                  'C': torch.tensor(C).reshape(n, n, n),
                  'associative': row_raw['associative'] == 'True',
                  'commutative': row_raw['commutative'] == 'True',
                  'unital': row_raw['unital'] == 'True',
                  'lambda_coords': json.loads(row_raw['lambda_coords']) if row_raw['lambda_coords'] != 'None' else None
            }
            yield row

def retrieve_C(n, p, filePath) :
    with open(os.path.join(filePath, f'algebras_n={n}_p={p}.csv'), 'r') as csvfile:
        reader = csv.DictReader(csvfile)
        for row_raw in reader:
            C = list(map(float, row_raw['C'].split()))  # Assuming flat structure
            row = {}
            row['C'] = torch.tensor(C).reshape(n, n, n)
            row['lambda_coords'] = json.loads(row_raw['lambda_coords']) if row_raw['lambda_coords'] != 'None' else None,
            for key in COLUMNS[2:]:
                row[key] = bool(int(row_raw[key]))
            yield row


def from_old_format_to_new_format(n, p, old_filePath, new_filePath, verbose=False) :
    assert os.path.exists(old_filePath), f"old_filePath {old_filePath} does not exist"
    assert old_filePath != new_filePath, "old_filePath and new_filePath must be different"
    os.makedirs(new_filePath, exist_ok=True)
    with open(os.path.join(new_filePath, f'algebras_n={n}_p={p}.csv'), 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=COLUMNS)
        writer.writeheader()

        N = p**(n**3)

        """
        We count:
        a = associative (regardless of commutative or unital)
        c = commutative (regardless of associative or unital)
        u = unital (regardless of associative or commutative)
        a_c = associative and commutative (regardless of unital)
        a_u = associative and unital (regardless of commutative)
        c_u = commutative and unital (regardless of associative)
        """
        a, c, u = 0, 0, 0
        a_c, a_u, c_u = 0, 0, 0

        """
        We also count the 2^3 = 8 principal categories:
        a_c_u : associative, commutative, unital
        a_c_nu : associative, commutative, not unital
        etc...
        """
        a_c_u = 0
        a_c_nu, a_nc_u, na_c_u = 0, 0, 0
        a_nc_nu, na_c_nu, na_nc_u = 0, 0, 0
        na_nc_nu = 0

        for old_row in tqdm(retrieve_C_old(n, p, old_filePath), total=N):
            row = create_row(
                old_row['C'].flatten().tolist(), 
                old_row['associative'], 
                old_row['commutative'],  
                old_row['unital'], 
                old_row['lambda_coords']
            )
            writer.writerow(row)

            a+=row['a']
            c+=row['c']
            u+=row['u']
            a_c+=row['a_c']
            a_u+=row['a_u']
            c_u+=row['c_u']
            a_c_u += row['a_c_u']
            a_c_nu += row['a_c_nu']
            a_nc_u += row['a_nc_u']
            na_c_u += row['na_c_u']
            a_nc_nu += row['a_nc_nu']
            na_c_nu += row['na_c_nu']
            na_nc_u += row['na_nc_u']
            na_nc_nu += row['na_nc_nu']

        metadata = {
            'N':N, 

            'a': [a, 100*a/N], 
            'c': [c, 100*c/N], 
            'u': [u, 100*u/N], 
            'a_c': [a_c, 100*a_c/N], 
            'a_u': [a_u, 100*a_u/N], 
            'c_u': [c_u, 100*c_u/N], 

            'a_c_u': [a_c_u, 100*a_c_u/N], 
            'a_c_nu': [a_c_nu, 100*a_c_nu/N], 
            'a_nc_u': [a_nc_u, 100*a_nc_u/N],
            'na_c_u': [na_c_u, 100*na_c_u/N],
            'a_nc_nu': [a_nc_nu, 100*a_nc_nu/N],
            'na_c_nu': [na_c_nu, 100*na_c_nu/N],
            'na_nc_u': [na_nc_u, 100*na_nc_u/N],
            'na_nc_nu': [na_nc_nu, 100*na_nc_nu/N]
        }
        if verbose:
            print("\n")
            #print(json.dumps(metadata, indent=4))
            pprint(metadata, indent=1, width=80, compact=True)
            # print('\n')
            # print_principal_categories(metadata, multiline=True)
        store_metadata(n, p, metadata, new_filePath)


###################################################################################
###################################################################################

def print_principal_categories(metadata, multiline=True):
    """
    Print the 8 principal categories (a, c, u and their negations)
    with counts and percentages in LaTeX-friendly format,
    in the fixed order: acu, ac\nu, a\nc u, na c u, a\nc\nu, na c\nu, na\nc u, na\nc\nu.
    """
    N = metadata["N"]

    def key_from_bools(a, c, u):
        return ("a" if a else "na") + "_" + ("c" if c else "nc") + "_" + ("u" if u else "nu")

    def token(var, is_pos):
        return var if is_pos else r"\bar{" + var + "}"

    def key_to_latex(key):
        parts = key.split("_")
        return "".join([
            token("a", parts[0] == "a"),
            token("c", parts[1] == "c"),
            token("u", parts[2] == "u"),
        ])

    # Your required fixed order
    order = [
        (1,1,1),  # acu
        (1,1,0),  # ac\nu
        (1,0,1),  # a\nc u
        (0,1,1),  # na c u
        (1,0,0),  # a\nc\nu
        (0,1,0),  # na c\nu
        (0,0,1),  # na\nc u
        (0,0,0),  # na\nc\nu
    ]

    parts = []
    for a, c, u in order:
        key = key_from_bools(bool(a), bool(c), bool(u))
        count = metadata[key][0]
        pct = round(100 * count / N, 3)
        label = key_to_latex(key)
        parts.append(f"${count} \\ ({pct}\\%) \\ {label}$,")

    if multiline:
        for p in parts:
            print(p)
    else:
        print(" ".join(parts))

###################################################################################
###################################################################################

def sample_random_C_per_category(n, p, filePath, k_per_cat=5, seed=None, show_progress=True, verbose=False):
    """
    Uniformly sample up to k_per_cat C-tensors from each of the 8 principal categories,
    using single-pass reservoir sampling. Reads category flags from the CSV rows.

    Args:
        n (int): dimension n of the algebra (C is n×n×n).
        p (int): prime p for the field Z/pZ.
        filePath (str): directory where the CSV file was stored (by compute_and_store_C).
        k_per_cat (int): maximum number of tensors to sample per category.
        seed (int, optional): random seed for reproducibility.
        show_progress (bool): whether to display tqdm progress bar.

    Returns:
        samples (dict): mapping category key -> list of sampled torch.Tensor (each of shape (n,n,n)).
                        Keys are the 8 principal categories:
                            'a_c_u', 'a_c_nu', 'a_nc_u', 'na_c_u',
                            'a_nc_nu', 'na_c_nu', 'na_nc_u', 'na_nc_nu'.
                        Each list has length ≤ k_per_cat.
        counts (dict): mapping category key -> total number of tensors seen in that category
                       across the full search space.

    Notes:
        - This uses reservoir sampling (Algorithm R) so the sample is unbiased,
          even though we only keep k_per_cat elements in memory per category.
        - This allows streaming over all p^(n^3) tensors without loading everything
          into memory at once.
        - Each row belongs to exactly one principal category, so the `break` after
          the first match is safe.
    """
    rng = random.Random(seed)
    samples = {cat: [] for cat in PRINCIPAL_CATEGORIES}
    counts  = {cat: 0  for cat in PRINCIPAL_CATEGORIES}

    total = p**(n**3) if show_progress else None
    for row in tqdm(retrieve_C(n, p, filePath), total=total, disable=not show_progress):
        for cat in PRINCIPAL_CATEGORIES:
            if row[cat]:  # row has booleans for each category
                counts[cat] += 1
                t = counts[cat]
                buf = samples[cat]
                if len(buf) < k_per_cat:
                    buf.append(row["C"])
                else:
                    j = rng.randint(0, t - 1)
                    if j < k_per_cat:
                        buf[j] = row["C"]
                break  # each row belongs to exactly one category
    if verbose:
        print("Sampled counts per category:")
        pprint({cat: len(samples[cat]) for cat in PRINCIPAL_CATEGORIES}, indent=1, width=80, compact=True)
        print("Total counts per category:")
        pprint(counts, indent=1, width=80, compact=True)
    return samples, counts


###################################################################################
###################################################################################

import ast
import torch

def structure_tensor_to_str(C : torch.Tensor) -> str :
    C = C.int().tolist()
    # Convert the tensor C to a string representation
    C_str = str(C).replace('\n', '').replace(' ', '').replace('tensor(', '').replace(')', '')
    return C_str


def str_to_structure_tensor(C_str : str) -> torch.Tensor :
    # Convert the string (e.g. [[[4,0],[5,0]],[[5,0],[0,5]]]) back to a Python list
    C_list = ast.literal_eval(C_str)
    # Convert the Python list to a torch tensor
    C_tensor = torch.tensor(C_list)
    return C_tensor

###################################################################################
###################################################################################

if __name__ == "__main__":
    
    # n, p = 2, 2
    # filePath=f"./structure_tensors"
    # compute_and_store_C(params.n, params.p, params.filePath, brute_force=False, verbose=True)

    # Params
    parser = argparse.ArgumentParser(description="Compute and store C")
    parser.add_argument("--n", type=int, default=2, help="n") 
    parser.add_argument("--p", type=int, default=2, help="p") 
    parser.add_argument("--filePath", type=str, help="")
    parser.add_argument("--bf", action="store_true", help="Check brute force")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    params = parser.parse_args()

    # Run
    compute_and_store_C(params.n, params.p, params.filePath, params.bf, verbose=params.verbose)

    #metadata = retrieve_metadata(params.n, params.p, params.filePath)
    
    all_C = retrieve_C(params.n, params.p, params.filePath) 
    for row in all_C :
        C = row['C']
        break
        if row['unital'] : 
            lambda_coords = row['lambda_coords']
            #print(lambda_coords)
            cond = is_ZpZ_solution(lambda_coords)
            if not cond :  print(C)