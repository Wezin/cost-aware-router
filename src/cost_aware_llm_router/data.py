from pathlib import Path
import pandas as pd
import ast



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
        


#Point to proper directory
data_directory = Path(__file__).resolve().parent.parent.parent / "data"

def load_routerbench(path=data_directory, filename="routerbench_0shot.pkl"):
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

def get_prompt_text(raw):
    """
    Takes data prompt and turn into a proper string
    Raw: prompt 
    Return: String version of raw
    """

    raw_to_list = ast.literal_eval(raw)

    #Each element in string is spaced by \n(new line). Seperates the instruction and question
    list_to_string = "\n".join(raw_to_list)

    return list_to_string



     


     
     
        

