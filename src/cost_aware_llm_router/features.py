import numpy as np
from sklearn.decomposition import PCA


def split(n_rows, setup_frac=0.2, seed=0):
    """
    Shuffle and split rows 20 80
    20% for setup(Fitting PCA, tuining beta, and training the supervised model)
    80% as the stream the routers learn from
    
    Params:
        n_rows:
            Number of rows to split
        set_frac:
            How to divide the split, 20 80 default
        seed:
            Seed for random shuffle
    """
    #Shuffle positions
    shuffled_positions = np.random.default_rng(seed).permutation(n_rows)

    #Get cutoff amount
    cut_point = int(n_rows * setup_frac)

    #Get first half of cut(20% for setup)
    for_setup = shuffled_positions[:cut_point]

    #Second half of cut (80% for router)
    for_stream = shuffled_positions[cut_point:]

    return for_setup, for_stream


def reduce_embeddings(setup_emb, stream_emb, n_components=32):
    """
    Reduce the size of embedded prompts from 384 to 32 while retaining distinction
    Lots of information is repeated in the 384 numbers, 32 makes it more focused 

    Param:
        setup_emb: setup rows
        stream_emb: stream rows
        n_compoentns: Number of components   
    returns:
        Reduced and normalized setup and stream embdeddings and the pca tool for explained variance numebr 
    """


    #Learn from setup embeddings to create pca tool 
    pca = PCA(n_components=n_components, random_state=0).fit(setup_emb)

    #reduce setup embeddings
    reduced_setup = pca.transform(setup_emb)
    #Reduce stream embeddings
    reduced_stream = pca.transform(stream_emb)

    #Normalize
    len_setup = np.linalg.norm(reduced_setup, axis=1, keepdims=True)
    len_stream = np.linalg.norm(reduced_stream, axis=1, keepdims=True)

    reduced_setup = reduced_setup / len_setup
    reduced_stream = reduced_stream / len_stream


    return reduced_setup, reduced_stream, pca





