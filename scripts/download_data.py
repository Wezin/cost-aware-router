from huggingface_hub import hf_hub_download
from pathlib import Path

#Point to proper directory
data_directory = Path(__file__).resolve().parent.parent / "data"

def download_routerbench(filename="routerbench_0shot.pkl", directory=data_directory):
    # Downloads dataset file from huggingface used for training
    # filename if the data rile to download, directory is where the download goes.
    # Params default to the specifc file to download and path that file should land
    # Return path of the downloaded file 

    #convert to path object
    download_directory = Path(directory).resolve()

    file_path = download_directory / filename

    #If file is already downloaded
    if file_path.is_file():
        print(f"Data already downloaded to: {file_path}")
        return Path(file_path)
    
    #Download
    file_path_download = hf_hub_download(repo_id="withmartian/routerbench", filename=filename, repo_type="dataset", local_dir=download_directory)
    print(f"Downloaded to: {file_path_download}")
    return file_path_download


if __name__ == "__main__":
    download_routerbench()




