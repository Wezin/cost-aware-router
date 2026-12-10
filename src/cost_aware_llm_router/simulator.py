import numpy as np


def build_arrays(dataset, model_names):
    """
    Turns the dataset into 2 NumPy grids so lookups inside the loop are instant
    Param:
        dataset: stream data of the dataset
        model_names: names of the models
    return:
        quality, grid containing Row(position of quesion), Column(Position of model name)
        Cost, grid containing Row(position of quesion), Column(Position of model name)
    
    """

    #Numpy grid of all quality score positions for each model
    quality = dataset[model_names].to_numpy()

    #NumPp grid of all total costs positions for each model
    cost_col = [f"{name}|total_cost" for name in model_names]
    cost = dataset[cost_col].to_numpy()

    return quality, cost


def run_simulation(router, X, quality, cost, p=1.0, noise=0.0, seed=0):
    """

    Param:
        router: any router object with choose or update
    X:
        stream features
    quality, cost:
        the stream grids(29197 x 11)
    p:
        probability a result gets feedback(1.0=always)
    noise:
        probability feedback is flipped(0.0=never)
    seed:
        controls arriaval order and feedback randomness
    """

    rng = np.random.default_rng(seed)
    n = X.shape[0]
    order = rng.permutation(n) # random arrival order for run

    #one slot per step
    arms = np.empty(n, dtype=int)
    qualities = np.empty(n)
    costs = np.empty(n)
    revealed = np.zeros(n, dtype=bool) #starts false

    for t in range(n): #t = number of steps(time)
        
        i = order[t] # Track question that arrives at step t
        x = X[i]

        a = router.choose(x) #routter chooses

        arms[t] = a #record decision
        qualities[t] = quality[i, a] # quality
        costs[t] = cost[i,a] #what its cost

        #Check if feedback given
        if rng.random() < p: 
            r = quality[i, a] 

            #is feedback honest
            if rng.random() < noise: #
                r = 1 - r
            router.update(x, a, r) #
            revealed[t] = True

    return {"arms": arms, "qualities": qualities, "costs": costs, "revealed":revealed, "order":order}


def summarize(result):
    """
    Use dictionary keys from simulation results to get specfic desired values

    Param:
        run_simulation results 
    
    """

    num_of_steps = len(result["costs"])

    mean_quality = float(result["qualities"].mean())

    total_cost = float(result["costs"].sum())

    feedback_rate = float(result["revealed"].mean())

    cost_per_question = float(total_cost /  num_of_steps)

    return {"mean_quality": mean_quality, "total_cost": total_cost, "feedback_rate": feedback_rate, "cost_per_question": cost_per_question}







