def read_dataset(file):
    with open(file, "r") as file:               # open file
        lines = file.readlines()[2:]            # skip the first 2 lines

    dataset = []
    for line in lines:
        values = line.strip().split()           # seperate data
        if len(values) < 9:
            continue                            # skip if have lower 9 data/line
        row = [float(v) for v in values]        # adjust string to float values
        dataset.append(row)

    return dataset

def read_cross(file):
    X = []
    Y = []
    with open(file, 'r') as file:
        lines = file.readlines()
        for i in range(0, len(lines), 3):
            input_line = lines[i+1].strip()
            target_line = lines[i+2].strip()
            input = list(map(float, input_line.split()))
            output = list(map(int, target_line.split()))    # one-hot vector
            X.append(input)
            Y.append(output.index(1))                  # store as class indeex (0 or 1)
    return X, Y

def split_features_targets(data):
    input = [row[:8] for row in data]           # first 8 features 
    output = [row[8] for row in data]           # nineth value is output
    return input, output

def shuffle_data(data):                                         # random shuffle
    def lcg(seed, a=1664525, c=1013904223, m=2**32):            # a: Multiplier / c: Increment / m: modulus 32 bits
        while True:
            seed = (a * seed + c) % m
            yield seed

    seed = 42                                   # reproducible random
    rand_gen = lcg(seed)

    n = len(data)                               # len(): number of rows
    for i in range(n - 1, 0, -1):               # Fisher–Yates shuffle
        r = next(rand_gen) % (i + 1)
        data[i], data[r] = data[r], data[i]

def k_fold_split(input, output, k, mode = 'regression'):        # k-fold cross-validation
    data = list(zip(input, output))                             # combine input and output together
    shuffle_data(data)                                          # random row data before k-fold cross-validation

    fold_size = len(data) // k
    folds = []

    min_out = 100.0
    max_out = 500.0

    for i in range(k):
        start = i * fold_size
        end = start + fold_size if i != k - 1 else len(data)    # last fold is all the rest

        test_set = data[start:end]
        train_set = data[:start] + data[end:]                   # out of test_set

        train_input = [row[0] for row in train_set]             # seperate input and output values
        train_output = [row[1] for row in train_set]
        test_input = [row[0] for row in test_set]
        test_output = [row[1] for row in test_set]

        if mode == 'regression':
            train_output = [(y - min_out) / (max_out - min_out) for y in train_output]
            test_output = [(y - min_out) / (max_out - min_out) for y in test_output]
        
        # For classification: do not normalize output

        folds.append((train_input, train_output, test_input, test_output))      # regression: normalized output

    return folds

def normalize_train_test(train_input, test_input):      # create min and max value for each column
    num_features = len(train_input[0])
    mins = [float('inf')] * num_features
    maxs = [float('-inf')] * num_features

    for row in train_input:
        for i in range(num_features):
            if row[i] < mins[i]:
                mins[i] = row[i]
            if row[i] > maxs[i]:
                maxs[i] = row[i]

    def normalize(input):
            norm_input = []
            for row in input:
                norm_row = []
                for i in range(num_features):
                    min_val = mins[i]
                    max_val = maxs[i]
                    if max_val == min_val:
                        norm = 0.0              # protected against divide-by-zero
                    else:
                        norm = (row[i] - min_val) / (max_val - min_val)
                    norm_row.append(norm)
                norm_input.append(norm_row)
            return norm_input

    norm_train_input = normalize(train_input)
    norm_test_input = normalize(test_input)

    return norm_train_input, norm_test_input

def denormalize_output(norm_value, min_out = 100, max_out = 500):
    return norm_value * (max_out - min_out) + min_out
