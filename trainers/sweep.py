import itertools

########################################################################################
########################################################################################

def generate_hyperparameter_combinations(hyperparameter_sweep):
    """
    Generate all possible combinations of hyperparameter values from the provided dictionary.

    Args:
        hyperparameter_sweep (dict): A dictionary where keys are hyperparameter names and 
                                     values are lists of possible values for those hyperparameters.

    Yields:
        dict: A dictionary representing one combination of hyperparameters, where each key
              is a hyperparameter name and each value is one of the possible values from the list.
    
    Example:
        hyperparameter_sweep = {
            "weight_decay": [0.001],
            "learning_rate": [0.1, 0.2],
        }
        
        for combination in generate_hyperparameter_combinations(hyperparameter_sweep):
            print(combination)
        
        Output:
        {'weight_decay': 0.001, 'learning_rate': 0.1}
        {'weight_decay': 0.001, 'learning_rate': 0.2}
    """
    keys = hyperparameter_sweep.keys()
    values = hyperparameter_sweep.values()
    
    # Use itertools.product to get all possible combinations of values
    for combination in itertools.product(*values):
        # Use zip to pair keys with the current combination of values
        yield dict(zip(keys, combination))

########################################################################################
########################################################################################

if __name__ == "__main__":

    hyperparameter_sweep = {
        "r_train": [0.2, 0.5, 0.8],
        "weight_decay": [0.001],
        "learning_rate": [0.1, 0.2],
    }

    combinations = generate_hyperparameter_combinations(hyperparameter_sweep)
    for combo in combinations:
        print(combo)