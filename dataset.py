def load_dataset(file_path):
    with open(file_path, "r") as f:
        lines = f.read().splitlines()
    dataset = [int(line.strip().replace(" ", "")) for line in lines if line.strip()]
    return dataset
