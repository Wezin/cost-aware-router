import numpy as np


#Base model for every router. Defines choose() and update
class Router:
    """
    Base class 
    Every model has choose() and update()
    
    """
    
    #Get model index
    def choose(self, x):
        raise NotImplementedError("Each router must implment choose()")

    def update(self, x, arm, reward):
        pass


class FixedRouter(Router):
    """
    Always returns the same arm
    Through this we get always cheapest and always best models.
    
    """

    def __init__(self, arm):
        self.arm = arm


    def choose(self, x):
        return self.arm
        

class RandomRouter(Router):
    """
    Router that returns a random model our of n_arms
    
    """

    def __init__(self, n_arms, seed=0):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)

    #Return random arm
    def choose(self, x):
        random_position = self.rng.integers(self.n_arms)
        return random_position
        
        