import torch
import torch.nn.functional as F
import numpy as np
import itertools
from typing import Tuple, List, Dict, Any, Union, Optional

#from math import comb
from math import factorial
def comb(n, k):
    if k > n: return 0
    return factorial(n) // (factorial(k) * factorial(n - k))


import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.gpt_like_algorithmic_data import ArithmeticTokenizer, EQUATIONS
from data.FDA.utils import C_x_y_np, C_x_y_batch_np, C_x_y_torch, C_x_y_batch_torch

DTYPE = torch.float32

########################################################################################
########################################################################################

def catalan_number(r: int) -> int:
    """
    Compute the (r-1)-th Catalan number, which represents the number of ways to fully parenthesize r elements.
    
    The Catalan number for (r-1) is defined as:
    
        C_{r-1} = (1 / r) * comb(2 * (r-1), (r-1))
    
    Args:
        r (int): The number of elements to parenthesize.
    
    Returns:
        int: The (r-1)-th Catalan number, indicating the number of unique operation sequences.
    """
    if r <= 1:
        return 1
    return comb(2 * (r - 1), r - 1) // r

########################################################################################
########################################################################################

def generate_operation_sequences(r: int, start_index=1) -> list:
    """
    Generate all possible unique operation sequences for a given number of elements r.
    
    This function generates all the ways to fully parenthesize r elements. 
    These operation sequences correspond to the application of binary operations, 
    where different ways of applying operations correspond to different parenthesizations.
    
    For example:
    
    - For r=2: ['(12)']
    - For r=3: ['(12)3', '1(23)']
    - For r=4: ['((12)(34))', '((1(23))4)', '(1((23)4))', '(((12)3)4)', '(1(2(34)))']
    
    The number of unique sequences corresponds to the (r-1)-th Catalan number.
    
    Args:
        r (int): The number of elements to parenthesize.
        start_index (int): The starting index for the sequence of elements (default is 1).
    
    Returns:
        list: A list of unique operation sequences representing all valid ways to fully parenthesize r elements.
    """

    if r == 1:
        return [str(start_index)]  # Only one element, return its index
    if r == 2:
        return [f"({start_index}{start_index + 1})"]  # Only one way to parenthesize two elements
    
    sequences = []
    for i in range(1, r):
        # Left subtree has i elements, right subtree has r - i elements
        left_sequences = generate_operation_sequences(i, start_index)
        right_sequences = generate_operation_sequences(r - i, start_index + i)
        
        # Combine left and right sequences
        for left_seq in left_sequences:
            for right_seq in right_sequences:
                # Build the sequence by combining left and right trees
                combined_sequence = f"({left_seq}{right_seq})"
                sequences.append(combined_sequence)
    
    assert len(sequences) == catalan_number(r)
    return sequences

########################################################################################
########################################################################################

def generate_operation_sequence_vocabulary(r: int) -> list:
    """
    Generate a list (vocabulary) of unique operation sequences for a given r.

    Args:
        r (int): The number of elements.

    Returns:
        dict: A vocabulary of unique operation sequences.
    """
    return {word : word_index for word_index, word in enumerate(generate_operation_sequences(r))}

########################################################################################
########################################################################################

def recursive_operations(C, points, p, index_offset=1):
    """
    Recursively apply binary operations (C_x_y) to a list of points and return all possible results along with 
    their operation sequences.

    Each recursive step applies a binary operation on two subgroups of the list, and the function ensures that all 
    possible ways of grouping the points (with corresponding parentheses) are explored. This generates all possible 
    parenthesized operation sequences.

    Suppose x1.x2 = C_x_y(C, x_1, x_2, p).

    * For r=2 points (x1, x2):
      - (x1.x2) -> '(12)'
    * For r=3 points (x1, x2, x3):
      - (x1.x2).x3 -> '((12)3)'
      - x1.(x2.x3) -> '(1(23))'
    * For r=4 points (x1, x2, x3, x4):
      - (x1.x2).(x3.x4) -> '((12)(34))'
      - (x1.(x2.x3)).x4 -> '((1(23))4)'
      - x1.((x2.x3).x4) -> '(1((23)4))'
      - ((x1.x2).x3)).x4 -> '(((12)3)4)'
      - x1.(x2.(x3.x4)) -> '(1(2(34)))'
    * Etc
    

    Args:
        C (np.ndarray): The tensor representing the non-commutative binary operation (of shape (n, n, n)).
        points (list): A list of points (tuples) to operate on.
        p (int): Modulo value.
        index_offset (int): Tracks the index of the current element being operated on.

    Returns:
        tuple: A tuple containing two lists:
               - results: The results of applying all operations.
               - sequences: The corresponding operation sequences.
    """
    if len(points) == 1:
        return [points[0]], [str(index_offset)]

    results = []
    sequences = []

    for i in range(1, len(points)):
        left_points = points[:i]
        right_points = points[i:]

        left_results, left_sequences = recursive_operations(C, left_points, p, index_offset)
        right_results, right_sequences = recursive_operations(C, right_points, p, index_offset + i)

        for l_result, l_sequence in zip(left_results, left_sequences):
            for r_result, r_sequence in zip(right_results, right_sequences):
                combined_result = C_x_y_np(C, l_result, r_result, p)
                operation_sequence = f"({l_sequence}{r_sequence})"
                results.append(combined_result)
                sequences.append(operation_sequence)

    return results, sequences

########################################################################################
########################################################################################

def generate_trivial_operation_sequence(order: int) -> str:
    """
    Generate the trivial operation sequence for a given order.
    The operation sequence follows the pattern:
      - For order 3: s=((12)3)
      - For order 4: s=(((12)3)4)
      - For order 5: s=((((12)3)4)5)
      - ...
      - For order i: s=f"({s[i-1]}{i})"
      - And so on...
    
    Args:
        order (int): The order of the operation.

    Returns:
        str: The trivial operation sequence.
    """
    if order == 2:
        return "(12)"
    # Start with the base case "(12)"
    sequence = "(12)"
    # Add parentheses and numbers in increasing order
    for i in range(3, order + 1):
        sequence = f"({sequence}{i})"
    return sequence

########################################################################################
########################################################################################

def generate_all_operations(p:int, n:int, C:Any, order:int, associative:bool=False):
    """
    Generate all possible r-order binary operations (C_x_y) on a set of points and their corresponding operation sequences.

    For each tuple of points, this function applies all possible recursive binary operations (C_x_y) and tracks the sequence 
    of operations. The unique sequences are stored in a vocabulary, and the operation sequences for each tuple are 
    stored as indices referring to the vocabulary.

    Args:
        p (int): Modulo value.
        n (int): The dimensionality of the points (e.g., 2D points, 3D points, etc.).
        C (np.ndarray): The tensor representing the non-commutative binary operation (shape (n, n, n)).
        order (int): The order of the binary operations to apply (i.e., number of points in each tuple).
        associative (bool): If True, operations follow the trivial order when order >= 3.

    Returns:
        tuple: A tuple containing:
               - points: The list of points generated.
               - tuples: The list of tuples of points on which operations are performed.
               - zs: The results of applying all operations.
               - operation_sequence_indices: The indices of the operation sequences (referring to the vocabulary).
               - operation_sequence_vocab: The vocabulary of unique operation sequences.
    """
    points = list(itertools.product(range(p), repeat=n))  # Generate p^n points
    tuples = list(itertools.product(points, repeat=order))  # p^{rn} Generate tuples of p^{rn} points (r-tuples)

    # Generate the vocabulary of operation sequences
    operation_sequence_vocab = generate_operation_sequence_vocabulary(order) # (r-1)^th Catalan number C(r-1)

    # Normally, the last case works for any order r, 
    # but we explain the cases r in {1, 2, 3} to allow a better understanding of the method.

    if order == 1:
        # For order 1, zs are simply the points themselves (no interaction)
        #tuples = points
        zs = [x for x in points] # p^n
        operation_sequence_indices = [operation_sequence_vocab["1"]  for _ in tuples] # p^n
    elif order==2:
        # Second order interaction
        zs = [C_x_y_np(C, x, y, p) for x, y in tuples] # p^{2n}
        operation_sequence_indices = [operation_sequence_vocab["(12)"] for _ in tuples] # p^{2n}
    elif associative and order >= 3:
        # Associative case for order >= 3 (Trivial order: (...((x1.x2).x3)...xr))
        zs = [] # p^{3n}
        operation_sequence_indices = [] # p^{3n}
        
        # Generate the trivial sequence (e.g., for order 4, it's (((12)3)4))
        trivial_operation_sequence = generate_trivial_operation_sequence(order)

        for t in tuples:
            result = t[0]
            for i in range(1, order):
                result = C_x_y_np(C, result, t[i], p)  # Perform the trivial associative operation
            zs.append(result)
            operation_sequence_indices.append(operation_sequence_vocab[trivial_operation_sequence])

    elif order == 3:
        # For order 3 (non-associative), compute both x1.(x2.x3) = C_x_y(C, x_1, C_x_y(C, x_2, x_3, p), p) and (x1.x2).x3 = C_x_y(C, C_x_y(C, x_1, x_2, p), x_3, p)
        zs = [] # 2 x p^{3n}
        operation_sequence_indices = [] # 2 x p^{3n}
        new_tuples = []
        for t in tuples:
            x1, x2, x3 = t
            # First possible sequence: (1(23))
            zs.append(C_x_y_np(C, x1, C_x_y_np(C, x2, x3, p), p))
            operation_sequence_indices.append(operation_sequence_vocab["(1(23))"])
            new_tuples.append(t)
            # Second possible sequence: ((12)3)
            zs.append(C_x_y_np(C, C_x_y_np(C, x1, x2, p), x3, p))
            operation_sequence_indices.append(operation_sequence_vocab["((12)3)"])
            new_tuples.append(t) 
        tuples = new_tuples # 2 x p^{3n}
    else :
        # Higher order (non-associative)
        zs = [] # C(r-1) x p^{rn}
        operation_sequence_indices = [] # C(r-1) x p^{rn}
        new_tuples = [] # C(r-1) x p^{rn}
        for t in tuples:
            result, sequences = recursive_operations(C, list(t), p) # C(r-1), C(r-1)
            zs.extend(result) # C(r-1)
            operation_sequence_indices.extend([operation_sequence_vocab[seq] for seq in sequences]) # C(r-1)
            new_tuples.extend([t for _ in range(len(result))]) # C(r-1)
        tuples = new_tuples # C(r-1) x p^{rn}
    # s = 1 if associative, else C(r-1) = (r-1)^th Catalan number
    # p^{n}, s x p^{rn}, s x p^{rn}, s x p^{rn}, C(r-1)
    return points, tuples, zs, operation_sequence_indices, operation_sequence_vocab

########################################################################################
########################################################################################

def reduce_spaces(s: str) -> str:
    """
    Reduces multiple consecutive spaces in a string to a single space.

    This function splits the input string `s` by any sequence of whitespace 
    (including spaces, tabs, and newlines) and joins the substrings back together 
    with a single space between them.

    Parameters:
    s (str): The input string containing substrings separated by any number of spaces.

    Returns:
    str: A string with multiple spaces reduced to a single space.
    
    Example:
    >>> reduce_spaces("ab c b         bb")
    'ab c b bb'
    """
    s = " ".join(s.split())
    return s.strip()

########################################################################################
########################################################################################

def format_tuple_with_operation_sequence(t:List[str], operation_sequence:str, operator:str, remove_border_parentheses:bool) -> str:
    """
    Format a tuple (x1, x2, ..., xr) according to a given parenthesis structure (operation sequence)
    and an operator. The function ensures that the parenthesis structure in the formatted output 
    matches exactly with the structure in the operation sequence.

    Example:
    For a tuple `t = ('22', '21', '11')`:
      - If the `operation_sequence = '((12)3)'` and `operator = 'C'`, the result will be:
        "( ( 22 C 21 ) C 11 )"
      - If the `operation_sequence = '(1(23))'` and `operator = 'C'`, the result will be:
        "22 C ( 21 C 11 )"

    Algorithm:
    1. **Iterate over the operation_sequence**:
       - For each character in the operation_sequence, we check whether it is a digit (which corresponds to an element 
         in the tuple) or a parenthesis.
    
    2. **Replace digits with tuple elements**:
       - When a digit `i` (like '1', '2', etc.) is encountered, it is replaced by the corresponding element from the tuple `t` (`t[i-1]`).
       - For example, if `t = ('22', '21', '11')` and the digit is '1', it will be replaced with '22' (the first element in `t`).

    3. **Operator Placement**:
       - After replacing a digit with a tuple element, the operator is placed based on the following conditions:
         - **After a digit** if the next character is another digit or an opening parenthesis `(`.
         - **Before a digit** if it is preceded by a closing parenthesis `)`.
       - This ensures that the operator is correctly placed between tuple elements, and never incorrectly placed inside or outside parentheses.
       
    4. **Handle Parentheses**:
       - Parentheses are added directly to the result without modification.
       - Spaces are added before closing parentheses and after opening parentheses to ensure proper spacing in the final output.
       
    5. **Remove any unnecessary spaces**:
       - After constructing the formatted result, any trailing or extra spaces are removed to produce a clean final output.

    6. **Remove any unnecessary parentheses**:
       - After constructing the formatted result, remove any extra parentheses at the start or end 
    

    Args:
        t (tuple): The tuple of elements (x1, x2, ..., xr) to format.
        operation_sequence (str): The parenthesis structure like '(1(23))' or '(12)3'.
        operator (str): The operator to place between the tuple elements (e.g., 'C').

    Returns:
        str: A formatted string representing the tuple with the operator and the correct parenthesis structure.
    """
    operator = f" {operator.strip()} " if operator or operator is not None else " "

    formatted_eq = ""
    element_index = 0
    
    # Iterate through the operation sequence
    for i, char in enumerate(operation_sequence):
        if char.isdigit():
            # Replace the digit with the corresponding tuple element
            element = t[int(char) - 1]
            formatted_eq += element
            # Automatically place the operator in the following conditions:
            # 1. If followed by another digit or an opening parenthesis '('
            if i + 1 < len(operation_sequence) and (operation_sequence[i + 1].isdigit() or operation_sequence[i + 1] == '('):
                #formatted_eq += f"{operator}"
                formatted_eq += f" {operator} "
        elif char == '(':
            # Add space after open parenthesis
            #formatted_eq += f"{char} "
            formatted_eq += f" {char} "
        elif char == ')':
            # Add space before closing parenthesis
            #formatted_eq += f" {char}"
            formatted_eq += f" {char} "
            # Automatically place operator before the closing parenthesis if followed by a digit or another closing parenthesis
            if i + 1 < len(operation_sequence) and ( operation_sequence[i + 1].isdigit() or operation_sequence[i + 1] == "("):
                #formatted_eq += f"{operator}"
                formatted_eq += f" {operator} "
        else:
            formatted_eq += char
    
    # Remove any extra spaces at the end
    formatted_eq = formatted_eq.strip()

    # Remove any extra parentheses at the start or end
    if remove_border_parentheses :
        if formatted_eq.startswith("("):
            formatted_eq = formatted_eq[1:]
        if formatted_eq.endswith(")"):
            formatted_eq = formatted_eq[:-1]

        # Remove any extra spaces at the end
        formatted_eq = formatted_eq.strip()

    # Replace any space (" ", "  ", "   ",  ...) to " ".
    formatted_eq = reduce_spaces(formatted_eq)

    return formatted_eq

########################################################################################
########################################################################################

def format_tuple_with_operation_sequence_multiple(tuples:List[List[str]], operation_sequences:List[str], operator:str, remove_border_parentheses:bool):
    assert len(tuples) == len(operation_sequences)
    equations = []
    for idx, (op_sequence, x1_xr) in enumerate(zip(operation_sequences, tuples)):
        # convert x1 .... xr  to strings
        t = ["".join(map(str, x)) for x in x1_xr]
        # formatted equation
        formatted_eq = format_tuple_with_operation_sequence(t, op_sequence, operator, remove_border_parentheses)            
        # Append the formatted equation to the list
        equations.append(formatted_eq)
    return equations

########################################################################################
########################################################################################

def make_FDA_data(
    p:int, n:int, C:Any, order:int=2, associative:bool=False, 
    operator:str="C", equality_sign:bool=False, 
    training_type="mlp_like", input_type='token', output_type='token'
    ) -> Union[Tuple[torch.Tensor, torch.Tensor, Any], Tuple[List[str], List[str]]]:
    """
    Generate data for learning the algebraic operation in a finite-dimensional algebra (FDA) defined over the field 
    \(\mathbb{F} = \mathbb{Z}/p\mathbb{Z}\), where \(C\) is the structure tensor of the algebra.

    In this context, the algebraic operation between two elements \(x\) and \(y\) in the algebra is defined as:

        (x · y)_k = x^T C[:,:,k] y (modulo p) for each k.

    The function can generate data for various types of training configurations (e.g., 'mlp_like', 'sequence_classification', 
    'gpt_like') and supports both tokenized and vectorized representations of inputs and outputs. The order of interaction 
    can also be specified, allowing for higher-order algebraic interactions beyond simple pairwise operations.

    Args:
        p (int): Prime number defining the finite field \(\mathbb{Z}/p\mathbb{Z}\).
        n (int): Dimensionality of the algebra (i.e., the size of vectors \(x\) and \(y\)).
        C (np.ndarray): Structure tensor of the algebra, of shape (n, n, n), defining the operation \(x · y\).
        order (int): Interaction order, specifying the number of elements in each tuple (e.g., 2 for pairwise, 3 for triplet interactions).
        associative (bool): If True, operations follow the trivial order when order >= 3.
        operator (str, optional): The operator used for equation generation in 'gpt_like' mode.
        training_type (str, optional): Specifies the type of data generation, one of ['mlp_like', 'sequence_classification', 'gpt_like'].
        input_type (str, optional): Specifies the format of the input data, either 'token' or 'vector'.
        output_type (str, optional): Specifies the format of the output data, either 'token' or 'vector'.

    Returns:
        Depending on the `training_type`, returns either:
        - (torch.Tensor, torch.Tensor, tokenizer): If 'mlp_like' or 'sequence_classification', it returns the input and output tensors along with the tokenizer used for encoding.
        - (List[str], List[str]): If 'gpt_like', it returns a list of tokenized points and algebraic equations.
    """

    assert training_type in ["mlp_like", "sequence_classification", "gpt_like"], "Invalid training type"
    assert input_type in ['token', 'vector'], "Invalid input type"
    assert output_type in ['token', 'vector'], "Invalid output type"
    
    #assert order > 2 or associative, "For order < 3, must be associative" 
    if order <= 2: associative = True

    # Get all possible operations and sequences for arbitrary `order`
    # s = 1 if associative, else C(r-1) = (r-1)^th Catalan number
    # p^{n}, s x p^{rn}, s x p^{rn}, s x p^{rn}, C(r-1)
    points, tuples, zs, operation_sequence_indices, operation_sequence_vocab = generate_all_operations(p, n, C, order, associative)
    operation_sequence_vocab_reverse = {word_index:word for word, word_index in operation_sequence_vocab.items()}

    ############################
    X_vectors = torch.Tensor([list(t) for t in tuples]) # (s x p^{rn}, r, n)
    y_vectors = torch.Tensor(zs)  # (s x p^{rn}, n)
    ############################
          
    if training_type == "mlp_like":
        tokens = ["".join(map(str, x)) for x in points] # p^n : 'x[1]x[2]...x[n]' for all (x_1, ..., x_n) in points = {0, ..., p-1}^n
        # Add parenthesized sequence
        if associative :
            # In this case, only one direction was used, from front to back.
            tokens += [operation_sequence_vocab_reverse[operation_sequence_indices[0]]] # p^n + s, s=1
        else :
            # Include all possible ways of doing operations : different ways r factors can be completely parenthesized 
            tokens += list(operation_sequence_vocab.keys()) # p^n + s, s=C(r-1)

        tokenizer = ArithmeticTokenizer(tokens)
    

        if input_type == 'vector':
            # For vector input, we directly use the tuples as the input data
            X = X_vectors + 0 # (s x p^{rn}, r, n)
            if order>=3 and not associative :
                # TODO
                # Encode in X the operation_sequence_indices
                pass
            X = X.to(dtype=DTYPE) # (s x p^{rn}, r, n)
        elif input_type == 'token':
            # For token input, encode the tuples as space-separated strings
            # [x1] [x2] ... [xr]
            equations = [" ".join("".join(map(str, x)) for x in t) for t in tuples] # s x p^{rn}
            # δ = 1 if order>=3 and not associative, 0 otherwise
            num_classes=p**n # p^n
            if order>=3 and not associative :
                # Add order encoding result : [x1] [x2] ... [xr] [?]
                equations = [eq + ' ' + operation_sequence_vocab_reverse[idx] for eq, idx in zip(equations, operation_sequence_indices)] # s x p^{rn}
                num_classes += len(operation_sequence_vocab) # p^n + δ x s
            X = tokenizer.encode(equations) # (s x p^{rn}, r+δ)
            X = F.one_hot(X, num_classes=num_classes) # (s x p^{rn}, r+δ, p^n + δ x s)
            X = X.to(dtype=DTYPE) # (s x p^{rn}, r+δ, p^n + δ x s)
        
        if output_type == 'vector':
            y = y_vectors + 0  # (s x p^{rn}, n)
            y = y.to(dtype=DTYPE) # (s x p^{rn}, n)
        elif output_type == 'token':
            y = tokenizer.encode(["".join(map(str, z)) for z in zs]).squeeze() # (s x p^{rn},)
            y = y.to(dtype=torch.long) # (s x p^{rn},)
        
        # ( (s x p^{rn}, r, n) or (s x p^{rn}, r+δ),  p^n + δ x s)), ((s x p^{rn}, r, n), (s x p^{rn}, n)), (s x p^{rn}, n) or (s x p^{rn},), _, _, _
        return (X, y), (X_vectors, y_vectors), tokenizer, torch.LongTensor(operation_sequence_indices), operation_sequence_vocab
    
    elif training_type == "sequence_classification":
        is_op = operator and (operator is not None) and operator.strip()!=""
        operator = f" {operator.strip()} " if is_op else " "
        
        tokens = ["".join(map(str, x)) for x in points] # p^n
        if is_op : tokens += [operator.strip()] # p^n + 1
        if equality_sign : tokens += ["="]  # p^n + 2
        if not associative : tokens += ["(", ")"]  # p^n + 3

        tokenizer = ArithmeticTokenizer(tokens)

        if input_type == 'vector':
            # For vector input, we directly use the tuples as the input data
            X = X_vectors + 0 # (s x p^{rn}, r, n)
            if order>=3 and not associative :
                # TODO
                # Encode in X the operation_sequence_indices
                pass
            X = X.to(dtype=DTYPE)
        elif input_type == 'token':
            if associative :
                # Generate equations with the operator between each tuple element
                # [x1] [op] [x2] [op] ... [op] [xr]
                equations = [f"{operator}".join("".join(map(str, x)) for x in t) for t in tuples] # s x p^{rn}
                if equality_sign : equations = [eq + ' =' for eq in equations] # s x p^{rn}
                # r tokens + (r-1) [op] = r + (r - 1) = 2r - 1
                X = tokenizer.encode(equations) # (s x p^{rn}, 2r - 1)
            else :
                # Generate equations with correct operation sequences based on the operation_sequence_indices and vocab
                # eg ( ( [x1] [op] [x2] ) [op] ... ) [op] [xr] )
                # Fetch the operation sequences
                operation_sequences = [operation_sequence_vocab_reverse[idx] for idx in operation_sequence_indices] # s x p^{rn}
                # Get the equations
                equations = format_tuple_with_operation_sequence_multiple(tuples, operation_sequences, operator, remove_border_parentheses=True) # s x p^{rn}
                
                if equality_sign : equations = [eq + ' =' for eq in equations] # s x p^{rn}
                # δ = 1 if remove_border_parentheses, 0 otherwise
                # r tokens + (r-1) [op] +  r-1-δ '(' + r-1-δ ')' = r + (r - 1) + r-1-δ + r-1-δ = 4r - 2δ - 3
                X = tokenizer.encode(equations) # (s x p^{rn}, 4r - 2δ - 1)
        
        if output_type == 'vector':
            y = y_vectors + 0  # (p^{rn}, n)
            y = y.to(dtype=DTYPE)
        elif output_type == 'token':
            y = tokenizer.encode(["".join(map(str, z)) for z in zs]).squeeze() # (p^{rn},)
            #y = y.to(dtype=torch.long)
    
        vocab_size = len(tokenizer.stoi)

        operator = operator.strip()
        return (X, y), (X_vectors, y_vectors), tokenizer, torch.LongTensor(operation_sequence_indices), operation_sequence_vocab, is_op, operator

    elif training_type == "gpt_like":
        is_op = operator and (operator is not None) and operator.strip()!=""
        operator = f" {operator.strip()} " if is_op else " "

        tokens = ["".join(map(str, x)) for x in points] # p^n
        if is_op : tokens += [operator.strip()] # p^n + 2
        #tokens += ["="] # p^n + 1
        if equality_sign : 
            eq_sign = ' = '
            tokens += ["="]  # p^n + 2
        else :
            eq_sign = " "

        if not associative : tokens += ["(", ")"] # p^n + 5

        if associative :
            # Generate equations with the operator between each tuple element
            # [x1] [op] [x2] [op] ... [op] [xr] = [z]
            equations = [
                f"{operator}".join("".join(map(str, x)) for x in t) + eq_sign + "".join(map(str, z))
                for t, z in zip(tuples, zs)
            ] # s x p^{rn}
        else :
            # Generate equations with correct operation sequences based on the operation_sequence_indices and vocab
            # eg ( ( [x1] [op] [x2] ) [op] ... ) [op] [xr] )  = [z]
            # Fetch the operation sequences
            operation_sequences = [operation_sequence_vocab_reverse[idx] for idx in operation_sequence_indices] # s x p^{rn}
            # Get the equations
            equations = format_tuple_with_operation_sequence_multiple(tuples, operation_sequences, operator, remove_border_parentheses=True) # s x p^{rn}
            # Add the result
            equations = [eq + eq_sign + "".join(map(str, z)) for eq, z in zip(equations, zs)] # s x p^{rn}
        
        return tokens, equations, (X_vectors, y_vectors), torch.LongTensor(operation_sequence_indices), operation_sequence_vocab

########################################################################################
########################################################################################

# def get_xyz(p, n, C):
#     points = itertools.product(list(range(p)), repeat=n) # p^n samples
#     points = list(points) # p^n samples
#     pairs = [(x,y) for x in points for y in points] # p^{2n} samples
#     zs = [C_x_y_np(C, x, y, p) for x, y in pairs]
#     return points, pairs, zs

# def make_FDA_data_order_2(p, n, C, operator:str=None, training_type="mlp_like", input_type='token', output_type='token') :
#     """Tensor stuffs"""

#     assert training_type in ["mlp_like", "sequence_classification", "gpt_like"]
#     assert input_type in ['token', 'vector']
#     assert output_type in ['token', 'vector']

#     points, pairs, zs = get_xyz(p, n, C) # p^n and p^{2n} samples

#     if training_type == "mlp_like" :
#         tokens = ["".join(map(str, x)) for x in points]
#         #tokens += [operator]
#         tokenizer = ArithmeticTokenizer(tokens)
        
#         if input_type == 'vector' :
#             X = torch.Tensor([[x, y] for x, y in pairs]) # (p^{2n}, 2, n)
#             X = X.to(dtype=DTYPE)
#         elif input_type == 'token':
#             X = tokenizer.encode(["".join(map(str, x)) + " " +  "".join(map(str, y)) for x, y in pairs]) # (p^{2n}, 2)
#             X = F.one_hot(X, num_classes=p**n) # (p^{2n}, 2, p^n)
#             X = X.to(dtype=DTYPE)
        
#         if output_type == 'vector': 
#             y = torch.Tensor(zs) # (p^{2n}, n)
#             y = y.to(dtype=DTYPE)
#         elif output_type == 'token':
#             y = tokenizer.encode(["".join(map(str, z)) for z in zs]).squeeze()
#             y = y.to(dtype=torch.long)
   
#         return X, y, tokenizer

#     elif training_type == "sequence_classification":
#         tokens = ["".join(map(str, x)) for x in points]
#         tokens += [operator]
#         tokenizer = ArithmeticTokenizer(tokens)        
        
#         if input_type == 'vector' :
#             X = torch.Tensor([[x, y] for x, y in pairs]) # (p^{2n}, 2, n)
#             X = X.to(dtype=DTYPE)
#         elif input_type == 'token':
#             X = tokenizer.encode(["".join(map(str, x)) + f' {operator} ' + "".join(map(str, y)) for x, y in pairs]) # (p^{2n}, 2)
#             #X = X.to(dtype=DTYPE)

#         if output_type == 'vector': 
#             y = torch.Tensor(zs) # (p^{2n}, n)
#             y = y.to(dtype=DTYPE)
#         elif output_type == 'token':
#             y = tokenizer.encode(["".join(map(str, z)) for z in zs]).squeeze()
#             #y = y.to(dtype=torch.long)

#         vocab_size = len(tokenizer.stoi)

#         return X, y, vocab_size

#     elif training_type == "gpt_like":

#         equations = ["".join(map(str, x)) + f' {operator} ' + "".join(map(str, y)) + ' = ' + "".join(map(str, z)) for ((x, y), z) in zip(pairs, zs)]
#         tokens = ["".join(map(str, x)) for x in points]

#         return tokens, equations

########################################################################################
########################################################################################

class EQUATIONS_FDA(EQUATIONS):
    @classmethod
    def get_equations_and_tokens(
        cls, 
        p:int, n:int, C:Any, order:int=2, associative:bool=False, 
        operator:str="C", equality_sign:bool=False, 
        # training_type="gpt_like", input_type='token', output_type='token',
        noise_level:float=0.0, shuffle:bool=True, seed=0,
        operand_length: Optional[int] = None) -> None:
        
        setattr(cls, "C", C)
        setattr(cls, "r", order)
        setattr(cls, "associative", associative)
        setattr(cls, "equality_sign", equality_sign)
        cls.X_vectors = None
        cls.y_vectors = None
        cls.operation_sequence_indices = None
        cls.operation_sequence_vocab = None
        is_op = operator and (operator is not None) and operator.strip()!=""
        operator = f"{operator.strip()}" if is_op else ""
        cls.VALID_OPERATORS[operator] = operator
        tokens, equations, dataset_name = super().get_equations_and_tokens(operators=[operator], p=p, q=n, m=C, noise_level=noise_level, seed=seed, operand_length=operand_length)
        if not cls.equality_sign : tokens = [token for token in tokens if token != "="]
        if not is_op : tokens = [token for token in tokens if token != operator]
        return tokens, equations, (cls.X_vectors, cls.y_vectors), cls.operation_sequence_indices, cls.operation_sequence_vocab, is_op, operator

    @classmethod
    def _make_binary_operation_data(cls, operator: str, p:int, q:int, m:List, is_symmetric:bool=False) -> List[str]:
        # p plays the role of p
        # q plays the role of n
        # m plays the role of C
        tokens, equations, (X_vectors, y_vectors), operation_sequence_indices, operation_sequence_vocab = make_FDA_data(
            p=p, n=q, C=cls.C, order=cls.r, associative=cls.associative, 
            operator=operator, equality_sign=cls.equality_sign, 
            training_type="gpt_like", input_type='token', output_type='token'
        )
        cls.X_vectors = X_vectors
        cls.y_vectors = y_vectors
        cls.operation_sequence_indices = operation_sequence_indices
        cls.operation_sequence_vocab = operation_sequence_vocab
        return tokens, equations

########################################################################################
########################################################################################

# if __name__ == "__main__":

#     operator = "C"
    
#     t=("00", "00", "00")
#     t=('22', '21', '11')
#     op_seqs = [ "(1(23))", "((12)3)"]
#     for operation_sequence in op_seqs:
#         formatted_result = format_tuple_with_operation_sequence(t, operation_sequence, operator, remove_border_parentheses=False)
#         print(t, operation_sequence, formatted_result)  

#     t=('10', '21', '32', '43')
#     op_seqs = ['((12)(34))', '((1(23))4)', '(1((23)4))', '(((12)3)4)', '(1(2(34)))']
#     for operation_sequence in op_seqs:
#         formatted_result = format_tuple_with_operation_sequence(t, operation_sequence, operator, remove_border_parentheses=False)
#         print(t, operation_sequence, formatted_result)  

# if __name__ == "__main__":

#     n=2
#     p=5
#     order=2 # r
#     associative=False
#     C = np.random.randint(low=0, high=p, size=(n, n, n), dtype='int')
        
#     # # Generate all r-order operations and sequences
#     # points, tuples, zs, operation_sequence_indices, operation_sequence_vocab = generate_all_operations(p, n, C, order=r, associative=associative)
#     # print("Points:", points)
#     # print("Tuples:", tuples)
#     # print("zs:", zs)
#     # print("Operation Sequence Vocabulary:", operation_sequence_vocab)
#     # print("Operation Sequence Indices:", operation_sequence_indices)

#     X, y, tokenizer, operation_sequence_indices, operation_sequence_vocab = make_FDA_data(
#         p, n, C, order, associative=associative, training_type="mlp_like", input_type='vector', output_type='vector')
#     print(X.shape, y.shape)

#     # for  vector input and output
#     x1, x2 = X[:, 0, :], X[:, 1, :] # (s x p^{rn}, n), (s x p^{rn}, n)
#     hat_y = C_x_y_batch_torch(torch.from_numpy(C).float(), x1, x2, p)
#     print(torch.equal(y, hat_y))

#     # operator = "C"
#     # X, y, vocab_size, operation_sequence_indices, operation_sequence_vocab = make_FDA_data(
#     #     p, n, C, order, associative=associative, operator=operator, training_type="sequence_classification", input_type='token', output_type='token')
#     # print(X.shape, y.shape, vocab_size)

#     # operator = "C"
#     # tokens, equations, operation_sequence_indices, operation_sequence_vocab = make_FDA_data(
#     #     p, n, C, order, associative=associative, operator=operator, training_type="gpt_like")
#     # print(len(tokens), len(equations))


    





