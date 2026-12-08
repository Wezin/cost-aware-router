from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from cost_aware_llm_router.data import load_routerbench, get_embedding_text


#Constants
DATA_DIRECTORY = Path(__file__).resolve().parent.parent / "data"

OUT_PATH = DATA_DIRECTORY / "embeddings.npz"

MODEL_NAME = "all-MiniLM-L6-v2"

def compute_embeddings(out_path=OUT_PATH, model_name=MODEL_NAME, force=False):
    """ 
    Turn a dataset's prompts(question portion) into numbers using sentence encoder and save to npz file
    param:
        out_path: The locations for embeddings to be saved
        model_name: model name of sentence encoder
        force: if true, recompute even if the file exists
    return:
        path of embeddings
    """

    out_path = Path(out_path)

    #If file is already computed
    if(out_path.is_file() and not force):
        print(f"Already computed at: {out_path}")
        return out_path
    
    #Load the dataset
    dataset = load_routerbench()

    #Get embedding text
    text = get_embedding_text(dataset)
    text_tolist = text.tolist()

    #Load sentence encoder
    model = SentenceTransformer(model_name)

    #Embed
    embeddings = model.encode(text_tolist, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    #Convert to float
    embeddings = embeddings.astype(np.float32)

    #Get sample_id 
    ids = dataset["sample_id"].to_numpy(dtype=str)
    #Save to npz file
    np.savez(out_path, embeddings=embeddings, sample_id=ids)

    #prints
    print(f"File path: {out_path}")
    print(f"Shape: {embeddings.shape}")

    return out_path


    

if __name__ == "__main__":
    compute_embeddings()
