from data_loader import read_dataset, read_cross, split_features_targets, k_fold_split, normalize_train_test, denormalize_output
from mlp import initialize_network, train_network, predict, evaluate_network

def adjust_parameters(mode = 'regression'):
    if mode == 'regression':
        epoch, learning_rate, momentum_rate, hidden_node = 500, 0.5, 0.9, 10
    elif mode == 'classification':
        epoch, learning_rate, momentum_rate, hidden_node = 200, 0.1, 0.7, 5
    try:
        print("Do you want to adjust training parameters? (y/n): ", end = "")
        adjust = input().strip().lower()

        if adjust == "y":
            try:
                epoch = int(input("Enter number of epochs: "))
            except:
                print("Invalid input. Use default epoch =", epoch)

            try:
                learning_rate = float(input("Enter learning rate (0.0 - 0.9): "))
            except:
                print("Invalid input. Use default learning rate =", learning_rate)

            try:
                momentum_rate = float(input("Enter momentum rate (0.0 - 1.0): "))
            except:
                print("Invalid input. Use default momentum rate =", momentum_rate)

            try:
                hidden_node = int(input("Enter number of hidden nodes: "))
            except:
                print("Invalid input. Use default hidden nodes =", hidden_node)

    except:
        print("Invalid input. Using default values.")

    print("\n--- Final Parameters ---")
    print("Epochs =", epoch)
    print("Learning Rate =", learning_rate)
    print("Momentum Rate =", momentum_rate)
    print("Hidden Nodes =", hidden_node)
    print("------------------------\n")

    return epoch, learning_rate, momentum_rate, hidden_node

def show_ascii_chart(scores, mode = 'regression'):                      # plot graph
    if mode == 'regression':                                            # regression's graph
        print("=== MSE per Fold (ASCII Chart) ===\n")

        max_mse = max(scores)
        scaled_scores = [max_mse / mse if mse != 0 else 1 for mse in scores]

        for i, (mse, scaled) in enumerate(zip(scores, scaled_scores)):
            bar = '=' * int(scaled * 10)
            print(f"Fold {i+1:2} | MSE: {mse:.4f} | {bar}")

        avg_mse = sum(scores) / len(scores)
        avg_scaled = max_mse / avg_mse if avg_mse != 0 else 1
        avg_bar = '*' * int(avg_scaled * 10)
        print(f"Average | MSE: {avg_mse:.4f} | {avg_bar}")
    
    elif mode == 'classification':                                      # classification's graph
        print("=== Accuracy per Fold (ASCII Chart) ===\n")

        avg = sum(scores) / len(scores)
        avg_percent = int(avg * 100)

        for i, acc in enumerate(scores):
            percent = int(acc * 100)
            bar = '=' * (percent // 2)  # 1 '#' = 2%
            print(f"Fold {i+1:2} | {percent:3}% | {bar}")

        avg_bar = '*' * (avg_percent // 2)                      # Draw average line
        print(f"Average | {avg_percent:3}% | {avg_bar}")

def regression(file, k_folds, n_epoch, learning_rate, hidden_node, momentum_rate):
    # Load and split dataset
    data = read_dataset(file)
    inputs, outputs = split_features_targets(data)
    folds = k_fold_split(inputs, outputs, k = k_folds, mode = "regression")

    scores = []

    for fold_idx, (train_input, train_output, test_input, test_output) in enumerate(folds):
        print(f"=== Fold {fold_idx + 1} ===")

        # Normalize input
        norm_train_input, norm_test_input = normalize_train_test(train_input, test_input)

        # Initialize network
        network = initialize_network(n_input = 8, hidden_node = hidden_node, n_output = 1)

        # Train network
        train_network(network, norm_train_input, train_output, learning_rate = learning_rate,
                      momentum_rate = momentum_rate, n_epoch = n_epoch, mode = "regression")

        # Evaluate
        predictions = [predict(network, row) for row in norm_test_input]
        actual = test_output
        mse = evaluate_network(predictions, actual)
        scores.append(mse)

        print(" ")
        for i, (pred, true) in enumerate(zip(predictions, test_output)):
            if i >= 5 : 
                break

            pred_denorm = denormalize_output(pred)
            true_denorm = denormalize_output(true)
            print(f"Predicted : {pred_denorm} | Actual : {true_denorm}")

        print(f"\nFold {fold_idx + 1}'s MSE =", mse, "\n")

    avg_mse = sum(scores) / len(scores)
    print("=== Final Results ===")
    print("Average MSE:", avg_mse, "\n")
    show_ascii_chart(scores, mode = 'regression')


def classification(file, k_folds, n_epoch, learning_rate, hidden_node, momentum_rate):
    inputs, outputs = read_cross(file)
    folds = k_fold_split(inputs, outputs, k = k_folds, mode = 'classification')

    scores = []

    for fold_idx, (train_input, train_output, test_input, test_output) in enumerate(folds):
        print(f"=== Fold {fold_idx + 1} ===")

        # Normalize input only
        norm_train_input, norm_test_input = normalize_train_test(train_input, test_input)

        # Initialize network (2 input features, N hidden nodes, 2 output classes)
        network = initialize_network(n_input = 2, hidden_node = hidden_node, n_output = 2)

        # Train
        train_network(network, norm_train_input, train_output,
                      learning_rate = learning_rate, momentum_rate = momentum_rate,
                      n_epoch = n_epoch, mode = "classification")

        # Predict
        predictions = [predict(network, row, mode = 'classification') for row in norm_test_input]
        acc = evaluate_network(predictions, test_output, mode = 'classification')
        scores.append(acc)

        # Show prediction results (first 5 only)
        print(" ")
        for i, (pred, true) in enumerate(zip(predictions, test_output)):
            if i >= 5:
                break
            
            # convert to one-hot vector if not be 
            pred_vector = [1, 0] if pred == 0 else [0, 1] if isinstance(pred, int) else pred
            true_vector = [1, 0] if true == 0 else [0, 1] if isinstance(true, int) else true

            print(f"Predicted : {pred_vector} | Actual : {true_vector}")

        # === Confusion Matrix for current fold ===
        TP = TN = FP = FN = 0
        for pred, true in zip(predictions, test_output):
            pred_idx = pred if isinstance(pred, int) else pred.index(max(pred))
            true_idx = true if isinstance(true, int) else true.index(max(true))

            if pred_idx == 1 and true_idx == 1:
                TP += 1
            elif pred_idx == 0 and true_idx == 0:
                TN += 1
            elif pred_idx == 1 and true_idx == 0:
                FP += 1
            elif pred_idx == 0 and true_idx == 1:
                FN += 1

        print("\nConfusion Matrix:")
        print(f"               Actual 0     Actual 1")
        print(f"Predicted 0      {TN:<12} {FN}")
        print(f"Predicted 1      {FP:<12} {TP}")

        print(f"\nFold {fold_idx + 1}'s Accuracy = {acc * 100:.2f}%\n")

    # Summary
    avg_acc = sum(scores) / len(scores)
    print("=== Final Results ===")
    print(f"Average Accuracy: {avg_acc * 100:.2f}%\n")
    show_ascii_chart(scores, mode = 'classification')

# ask user to select type of machine learning
print("'r' = Regression | 'c' = Classification")
print("You want to train data by which type? (r/c): ", end = "")
adjust = input().strip().lower()

if adjust == "r":
    n_epoch, learning_rate, momentum_rate, hidden_node = adjust_parameters(mode = 'regression')
    file = "Flood_dataset.txt"
    regression(file, k_folds = 10, n_epoch = n_epoch,
                   learning_rate = learning_rate, hidden_node = hidden_node, momentum_rate = momentum_rate)

elif adjust == "c":
    n_epoch, learning_rate, momentum_rate, hidden_node = adjust_parameters(mode = "classification")
    file = "cross_pat.txt"
    classification(file, k_folds = 10, n_epoch = n_epoch,
                   learning_rate = learning_rate, hidden_node = hidden_node, momentum_rate = momentum_rate)