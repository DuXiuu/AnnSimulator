#ifndef NEURON_HPP
#define NEURON_HPP

#include <vector>
#include <memory>
#include "ActivationFunction.hpp"

// Lightweight Synapse struct representing a connection between neurons
struct Synapse {
    int target_neuron_idx; // Index within the next layer
    double weight;
};

class Neuron {
public:
    Neuron(double bias, int activation_type);

    // Calculate the neuron's output based on a weighted sum of inputs
    void feedForward(const std::vector<double>& layer_inputs);

    // Get the current output value of the neuron
    double getOutput() const;

    // Add a connection to a neuron in the next layer
    void addOutputSynapse(int target_idx, double weight);

    // Get all outgoing connections from this neuron
    const std::vector<Synapse>& getOutputSynapses() const;
    
    // Set the bias of the neuron
    void setBias(double bias);

    // Get the bias of the neuron
    double getBias() const;

private:
    double m_bias;
    double m_output;
    std::unique_ptr<ActivationFunction> m_activationFunction;
    std::vector<Synapse> m_output_synapses; // Connections to the next layer
};

#endif // NEURON_HPP