from pathlib import Path
import pandas as pd
import ast
import numpy as np

#Constants
DATA_DIRECTORY = Path(__file__).resolve().parent.parent.parent / "data" #Point to proper directory
EMBEDDINGS_PATH = DATA_DIRECTORY / "embeddings.npz"



#get the model names
def get_model_names(dataframe):
    """ 
    Get the model names
    dataframe: A dataframe to look through
    return a list of the model names
    
    """

    model_names = []

    for item in dataframe.columns:
        if (item.endswith("|total_cost")):
                model_names.append(item.split("|")[0])

    return model_names
        


def load_routerbench(path=DATA_DIRECTORY, filename="routerbench_0shot.pkl"):
    """
    Loads routerbench data file and convert python object numbers to real numbers
    path takes .pkl folder location
    Raises: if pkl file is not in designated place
    returns dataframe of data
    """

    #Convert to absoulte path object
    data_path = Path(path).resolve()

    file_loc = data_path / filename


    #If file is not in proper place
    if not file_loc.is_file():
        raise FileNotFoundError(f"RouterBench file not found in: {file_loc} \n Run download script (python scripts/download_data.py)")

    #Read file
    data = pd.read_pickle(file_loc)

    #get model names
    model_names = get_model_names(data)

    # convert python object numbers to real numbers:
    for model in model_names:
        #Convert every value under the model name to numeric
        data[model] = pd.to_numeric(data[model])
        data[model + "|total_cost"] = pd.to_numeric(data[model + "|total_cost"])

    return data


#Parse through prompt column
def parse_prompt(raw):
    """
    Takes raw prompt string  and converts to it into a a list of the prompt's parts
    param:
    raw = dataset
    return: a list of prompts
    """
    return ast.literal_eval(raw)

def get_prompt_text(raw):
    """
    Takes data prompt and turn into a proper string
    Raw: prompt 
    Return: String version of raw
    """

    raw_to_list = parse_prompt(raw)

    #Each element in string is spaced by \n(new line). Seperates the instruction and question
    list_to_string = "\n".join(raw_to_list)

    return list_to_string


     

def get_shared_instruction_benchmarks(dataframe, parsed):
    """
    From a dataset and parsed list of 2 part prompts, step by step retruns a set presenting the benchmarks with multie part prompts with the same instruction part
    param:
        dataframe: The routerbench dataset
        parsed: series of all prompts
    return:
        A set of all eval_names with 2 part prompts with identical first parts
    
    """

    #Get all prompt lengths (List of prompt list lengths)
    number_of_parts = parsed.map(len)

    #Get all first parts of the prompts (instructions)
    first_part = parsed.map(lambda p: p[0])

    #group prompts by eval_nam given how many unique prompt beginnings they have 
    num_unique_instructions_list = first_part.groupby(dataframe["eval_name"]).nunique()

    # eval_name true or false if they have 2 parts
    two_part_eval = (number_of_parts == 2).groupby(dataframe["eval_name"]).all()

    #combine
    combine_groups = two_part_eval & (num_unique_instructions_list == 1)

    shared = combine_groups[combine_groups]

    #Only indexes (Names of eval_name)
    shared = set(shared.index)

    return shared


def get_embedding_text(dataframe):
    """
    Return text to be embedded for each question as a series with the same index. For benchmark, where the prompt has exactly two parts with the first part being the same as other prompts of the same benchmark, only the second part is kept and to be embeded. The long first shared instruction part does not help the encoder distinquish questions. 
    param:
        dataset
    return:
        series with prompt questions
    
    """

    #prompts to list of string(s)
    parsed_prompts = dataframe["prompt"].apply(parse_prompt)

    #prompts to joined strings
    joined_prompts = parsed_prompts.map("\n".join)

    #Get set of eval with 2 part prompts with recurring first parts
    eval_name_multi = get_shared_instruction_benchmarks(dataframe, parsed_prompts)

    #df of eval_names with 2 parts
    new_list = dataframe["eval_name"].isin(eval_name_multi)


    joined_prompts.loc[new_list] = parsed_prompts[new_list].map(lambda p: p[1])

    return joined_prompts


def load_embedding(dataset, path=EMBEDDINGS_PATH):
    """
    Load embeddings and make sure they line up with the DataFrame by order
    param:
        dataset: the dataset
    raises:
        FileNotFound: if embedding file not in proper location. Suggest compute rerun
        ValueError: If the sample_id is not in the same order as the dataset's id order, raise value error and suggest compute rerun with force True or make sure dataset is ran unmodified
    return:
        numpy array of embedded prompts
    """

    #Check if file is in location
    if not path.is_file():
        raise FileNotFoundError(f"File not in location: {path} | run python scripts/compute_embedding.py")

    #Load file
    with np.load(path) as data:
        embeddings = data["embeddings"]
        saved_ids = data["sample_id"]

    #Make sure embedding data aligns 
    if not (np.array_equal(saved_ids, dataset["sample_id"].to_numpy(dtype=str))):
        raise ValueError("embedding does not match the dataset row orde(sample_id mismatch). Pass the dataset unchange or rerun compute_embedding.py but with force=True")

    return embeddings



    

















     


     
     
        

