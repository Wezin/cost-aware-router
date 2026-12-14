import numpy as np
import pandas as pd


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


def summarize(result, target=None, block=500):
    """
    Takes raw run_simulator output and returns a summarize dictionary of the results

    Param:
        results: run_simulation results (dictionary)
        target: the quality target. Given only to target based routers
        block: NUmber of questions per block for the target matrics
    
    """
    quality = result["qualities"]
    
    
    output = {
        "num_of_steps": len(result["costs"]),
        "mean_quality": float(quality.mean()),
        "total_cost":  float(result["costs"].sum()),
        "feedback_rate": float(result["revealed"].mean()),
        "cost_per_question":  float(result["costs"].mean()),
        "late_quality": float(quality[-2000:].mean()), #last 2k questions
    }

    #If router was target based
    if target is not None:
        n_blocks = len(quality) // block #only whole blocks, drop the leftover at end
        block_means = quality[: n_blocks * block].reshape(n_blocks, block).mean(axis=1) 
        output["below_target"] = float((block_means < target).mean()) #fraction of blocks below target over the whole run
        output["below_target_late"] = float((block_means[4:] < target).mean()) #same but skip first 4 blocks

        output["mean_shortfall"] = float(np.maximum(0, target - block_means).mean()) #average amount a block fall short of the target
        output["below_target_tol"] = float((block_means < target - 0.02).mean()) #Fraction of blocks more then 0.02 below target

    return output


def oracle_choices(quality, cost):
    """
    Looks at the answers directly to find the best suited arm. 
    This acts as a point of reference so we can compare the models we use later with this in order to know how good or bad our model is
    
    """
    #Get best scores each question
    best_score = quality.max(axis=1, keepdims=True)

    #Get true/false grid, indicating 
    best = (quality == best_score)

    #exclude models that did not reach the best score
    best_costs = np.where(best, cost, np.inf)

    #cheapest remaining model for each row
    arms = best_costs.argmin(axis=1)

    return arms




def run_seeds(make_router, X, Q, C, seeds=(0, 1, 2), p=1.0, noise=0.0, target=None):
    """ 
    Run same settings with multiple seeds

    returrn mean and STF of each metric

    """
    rows = []
    for seed in seeds: 
        router = make_router(seed) #new router per seend
        result = run_simulation(router, X, Q, C, p=p, noise=noise, seed=seed)
        rows.append(summarize(result, target=target))
    dataframe = pd.DataFrame(rows)
    out = dataframe.mean().to_dict()
    out.update({f"{k}_std": v for k, v in dataframe.std().to_dict().items()})
    return out




