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
        
    
class LinearBelief:
    """
    What the router believes about one model's skill (Bayesian linear regression)
    
    """

    def __init__(self, dim, prior=1.0):

        #A starts as the identity matrix | dim x dim grid(32 x 32)
        self.A = prior * np.eye(dim) 

        #b starts at 0
        self.b = np.zeros(dim)

    def update(self, x, reward):

        #count direction quiestion covers
        self.A += np.outer(x, x)

        #update b with reward X x
        self.b += reward * x

    def mean(self):
        #Calcualte Theta aka best guess of model skill
        return np.linalg.solve(self.A, self.b)

    def sample(self, rng, scale):
        #Random estimated skill profile 
        cov = scale**2 * np.linalg.inv(self.A)
        return rng.multivariate_normal(self.mean(), cov)

class BanditRouter(Router):
    """
    Bandit router base class
    one linear belief per model,
    shared update
    
    """
    def __init__(self, n_arms, dim, prices, beta=1.0, seed=0):

        #Each model gets there own belief
        self.beliefs = [LinearBelief(dim) for _ in range(n_arms)]

        #Each model's normalized price
        self.prices = prices

        #fixed beta value(how much money matters dial)
        self.beta = beta 

        self.rng = np.random.default_rng(seed)

    def update(self, x, arm, reward):
        return self.beliefs[arm].update(x, reward)
        
class ThompsonRouter(BanditRouter):
    """
    Get plausable skill profile per model and score it.
    
    """

    def __init__(self, n_arms, dim, prices, beta=0.3, seed=0, scale=0.5):
        super().__init__(n_arms, dim, prices, beta, seed)
        self.scale = scale #Range the skill is drawn frmo
        self.n_arms = n_arms
    def choose(self, x):
        scores = np.empty(self.n_arms)
        for a in range(self.n_arms):

            #Get random skill profile from models range
            theta = self.beliefs[a].sample(self.rng, self.scale) 

            #Dot product to get predicted quality
            predicted_quality = theta @ x

            #model price to quality scores
            scores[a] = predicted_quality - self.beta * self.prices[a]
        
        return np.argmax(scores)
    

class CTSRouter(ThompsonRouter):
    """
    Constrained Thompson sampling that aims to keep the quality at or above the target through a self adjusting lambda(replaces beta)
    """

    def __init__(self, n_arms, dim, prices, target, seed=0, scale=0.1, 
                 lam=3.0, step=0.1, smoothing=0.02): #put target temp removed for testing
        super().__init__(n_arms, dim, prices, beta=0.0, seed=seed, scale=scale)

        #The quality  floor
        self.target = target

        #Lambda wtih starting dial value
        self.lam = lam

        #How fast lambda reacts
        self.step = step

        # How fast recent quality reacts
        self.smoothing = smoothing

        #Estimate of recent quality, starting at target
        self.recent = target

        #For tracking lam over time
        self.lam_history = []


    def choose(self, x):
        """
        Same as thompson except 
        """
        scores = np.empty(self.n_arms)
        for a in range(self.n_arms):
            theta = self.beliefs[a].sample(self.rng, self.scale)
            q = theta @ x
            
            #Only change, using lambda no beta
            scores[a] = self.lam * q - self.prices[a]

        return np.argmax(scores)

    def update(self, x, arm, reward):
        #Same as thompson
        super().update(x, arm, reward)

        #Update recent
        self.recent = (1 - self.smoothing) * self.recent + self.smoothing * reward

        #Update dial
        self.lam = max(0.0, self.lam + self.step * (self.target - self.recent))
        self.lam_history.append(self.lam)