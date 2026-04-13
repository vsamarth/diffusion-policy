from datasets import load_dataset
import numpy as np

def download_and_inspect():
    print("Downloading lerobot/pusht dataset from Hugging Face...")
    # This will download the dataset and cache it locally
    ds = load_dataset("lerobot/pusht", split="train")
    
    print("\nDataset structure:")
    print(ds)
    
    # Inspect a single sample
    sample = ds[0]
    print("\nKeys in a single sample:")
    print(sample.keys())
    
    # Push-T typically has 'observation.state' and 'action'
    if 'observation.state' in sample:
        state = np.array(sample['observation.state'])
        action = np.array(sample['action'])
        print(f"\nExample State shape: {state.shape}")
        print(f"Example Action shape: {action.shape}")
        print(f"Example State: {state}")
        print(f"Example Action: {action}")
    else:
        # Some versions might have different naming conventions
        # Let's see what's actually there
        for key in sample.keys():
            if isinstance(sample[key], list):
                print(f"Key '{key}' is a list of length {len(sample[key])}")
            else:
                print(f"Key '{key}' type: {type(sample[key])}")

if __name__ == "__main__":
    download_and_inspect()
