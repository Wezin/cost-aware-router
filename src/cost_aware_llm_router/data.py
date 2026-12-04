from pathlib import Path
import pandas as pd
import pickle



#get the model names
def get_model_names(dataframe):
    # model names
    # dataframe A dataframe to look through
    # return a list of the model names

    model_names = []

    for item in dataframe.columns:
        if (item.endswith("|total_cost")):
                model_names.append(item.split("|")[0])

    return model_names
        


#Point to proper directory
pkl_location = Path(__file__).resolve().parent.parent.parent / "data"

def load_routerbench(path=pkl_location):
    # Loads routerbench data file and convert python object numbers to real numbers
    # path takes .pkl folder location
    # returns dataframe of data

    #Convert to absoulte path object
    data_path = Path(path).resolve()

    file_loc = data_path / "routerbench_0shot.pkl"


    #If file it no in proper place
    if not file_loc.is_file():
        raise FileNotFoundError(f"RouterBench file not found in: {file_loc}. | Run download scipt")

    with open(file_loc, "r") as file:
        data = pickle.load(file)

        model_names = get_model_names(data)

        # convert python object numbers to real numbers:
        for model in model_names:
            #Convert every value under the model name to numeric
            data[model] = pd.to_numeric(data[model])
            data[model + "|total_cost"] = pd.to_numeric(data[model + "|total_cost"])

    return data


        

