#ifndef LAYER_HPP
#define LAYER_HPP

#include <vector>
#include <memory>
#include "Neuron.hpp"

class Layer {
public:
    // Constructor, creates a specified number of neurons
    Layer(int neuron_count, double initial_bias, int activation_type);

    // Perform forward propagation based on the previous layer's outputs
    void feedForward(const Layer& prev_layer);

    // For the input layer, set neuron outputs directly from input values
    void setInput(const std::vector<double>& inputs);

    // Get the outputs of all neurons in this layer
    std::vector<double> getOutputs() const;

    // Get a pointer to a neuron in the layer
    Neuron* getNeuron(int index);
    const Neuron* getNeuron(int index) const;

    // Get the number of neurons in this layer
    size_t getNeuronCount() const;

private:
    std::vector<std::unique_ptr<Neuron>> m_neurons;
};

#endif // LAYER_HPP
