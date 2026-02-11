import math

# Activation Functions
def relu(x):
    return max(0, x)

def sigmoid(x):
    return 1 / (1 + math.exp(-x))


# Forward Pass Implementation
def forward_pass(inputs):
    print("Input Layer:")
    print(inputs)

    # -------- Hidden Layer --------
    # Weights and biases (hardcoded)
    hidden_weights = [
        [0.2, 0.4],   # Weights for hidden neuron 1
        [0.7, 0.3]    # Weights for hidden neuron 2
    ]
    hidden_biases = [0.5, 0.1]

    hidden_layer_output = []

    print("\nHidden Layer Computation:")
    for i in range(2):
        weighted_sum = 0
        for j in range(len(inputs)):
            weighted_sum += inputs[j] * hidden_weights[i][j]

        weighted_sum += hidden_biases[i]
        activated_output = relu(weighted_sum)

        hidden_layer_output.append(activated_output)

        print(f"Neuron {i+1}: Weighted Sum = {weighted_sum}, After ReLU = {activated_output}")

    # -------- Output Layer --------
    output_weights = [0.6, 0.9]
    output_bias = 0.2

    weighted_sum_output = 0
    for i in range(len(hidden_layer_output)):
        weighted_sum_output += hidden_layer_output[i] * output_weights[i]

    weighted_sum_output += output_bias
    final_output = sigmoid(weighted_sum_output)

    print("\nOutput Layer Computation:")
    print(f"Weighted Sum = {weighted_sum_output}")
    print(f"Final Output (After Sigmoid) = {final_output}")

    return final_output


# -------- Main Program --------
inputs = [1.0, 0.5]  # Example input values
output = forward_pass(inputs)
