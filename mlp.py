def initialize_network(n_input, hidden_node, n_output):
    hidden_layer = []
    for i in range(hidden_node):
        weights = random_weight(n_input, seed_offset = i)
        neuron = {
            'weights': weights,
            'delta_w': [0.0] * len(weights),                # add for momentum
        }
        hidden_layer.append(neuron)

    output_layer = []
    for _ in range(n_output):
        weights = random_weight(hidden_node)
        neuron = {
            'weights': weights,
            'delta_w': [0.0] * len(weights),                # add for momentum
        }
        output_layer.append(neuron)

    return [hidden_layer, output_layer]

def random_weight(n, seed_offset = 0):                      # Return list of n random weights and 1 bias weight
    weights = []
    seed = 1 + seed_offset                                  # simple seed to generate consistent results
    a, c, m = 1664525, 1013904223, 2**32
    for i in range(n + 1):                                  # +1 for bias
        seed = (a * seed + c) % m
        weight = (seed % 2000) / 1000.0 - 1.0               # value in range [-1.0, 1.0]
        weights.append(weight)
    return weights

def activate(weights, inputs):                              # calculate sum of weight and bias
    activation = weights[-1]                                # bias is the last weight
    for i in range(len(inputs)):
        activation += weights[i] * inputs[i]
    return activation

def exp(x, terms = 20):                                     # Taylor series approximation for e^x
    result = 1.0
    term = 1.0
    for i in range(1, terms):
        term *= x / i
        result += term
    return result

def sigmoid(activation):                                    # activation function (sigmoid)
    return 1.0 / (1.0 + exp(-activation))

def sigmoid_derivative(output):                             # sigmoid derivative
    return output * (1.0 - output)

def forward_propagate(network, row):
    inputs = row
    for layer in network:
        new_inputs = []
        for neuron in layer:
            activation = activate(neuron['weights'], inputs)
            neuron['output'] = sigmoid(activation)
            new_inputs.append(neuron['output'])
        inputs = new_inputs
    return inputs                                           # outputs from output layer

def backward_propagate_error(network, expected):
    for i in reversed(range(len(network))):                 # from output layer back to input layer
        layer = network[i]
        errors = []

        if i == len(network) - 1:                           # output layer
            for j in range(len(layer)):
                neuron = layer[j]
                error = expected[j] - neuron['output']
                errors.append(error)
        else:                                               # hidden layer
            for j in range(len(layer)):
                error = 0.0
                for neuron in network[i + 1]:
                    error += neuron['weights'][j] * neuron['delta']
                errors.append(error)

        for j in range(len(layer)):                         # calculate delta of each neuron 
            neuron = layer[j]
            neuron['delta'] = errors[j] * sigmoid_derivative(neuron['output'])

def update_weights(network, row, learning_rate, momentum_rate):
    for i in range(len(network)):
        inputs = row if i == 0 else [neuron['output'] for neuron in network[i - 1]]
        
        for neuron in network[i]:
            for j in range(len(inputs)):
                delta = learning_rate * neuron['delta'] * inputs[j] + momentum_rate * neuron['delta_w'][j] 
                neuron['weights'][j] += delta
                neuron['delta_w'][j] = delta                                                        # store for next update
            bias_delta = learning_rate * neuron['delta'] + momentum_rate * neuron['delta_w'][-1]    # bias weight update
            neuron['weights'][-1] += bias_delta
            neuron['delta_w'][-1] = bias_delta

def train_network(network, train_X, train_Y, learning_rate, momentum_rate, n_epoch, mode = 'regression'):
    for epoch in range(n_epoch):
        sum_error = 0.0
        for i in range(len(train_X)):
            # --- 1. Forward ---
            outputs = forward_propagate(network, train_X[i])

            # --- 2. Calculate error for output node ---
            expected = [train_Y[i]]                         # use one-hot for classification
            sum_error += (expected[0] - outputs[0]) ** 2

            # --- expected for each mode ---
            if mode == 'regression':
                expected = [train_Y[i]]
            elif mode == 'classification':
                # one-hot encoding
                class_count = len(network[-1])
                expected = [0.0] * class_count
                expected[train_Y[i]] = 1.0

            # --- error ---
            for j in range(len(expected)):
                sum_error += (expected[j] - outputs[j]) ** 2
            
            # --- 3. Backpropagation ---
            backward_propagate_error(network, expected)

            # --- 4. Update weights ---
            update_weights(network, train_X[i], learning_rate, momentum_rate)

        # --- 5. Print average error ---
        avg_error = sum_error / len(train_X)

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1} | AV Error = {avg_error}")
        
def predict(network, row, mode = 'regression'):             # predict data
    outputs = forward_propagate(network, row)
    if mode == 'regression':
        return outputs[0]
    elif mode == 'classification':
        return outputs.index(max(outputs))                  # class index
    return outputs[0]

def evaluate_network(predictions, actuals, mode = 'regression'):
    if mode == 'regression':
        total_error = 0.0
        for pred, act in zip(predictions, actuals):
            total_error += (pred - act) ** 2
        mse = total_error / len(predictions)
        return mse
    elif mode == 'classification':
        correct = 0
        for pred, act in zip(predictions, actuals):
            if pred == act:
                correct += 1
        return correct / len(predictions)                   # accuracy




