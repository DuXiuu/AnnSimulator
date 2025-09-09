#include "Neuron.hpp"
#include <numeric> // For std::accumulate

Neuron::Neuron(double bias, int activation_type) 
    : m_bias(bias), m_output(0.0) {
    switch (activation_type) {
        case 0: m_activationFunction = std::make_unique<Linear>(); break;
        case 1: m_activationFunction = std::make_unique<Sigmoid>(); break;
        case 2: m_activationFunction = std::make_unique<Tanh>(); break;
        case 3: m_activationFunction = std::make_unique<ReLU>(); break;
        default: m_activationFunction = std::make_unique<Linear>(); break;
    }
}

void Neuron::feedForward(const std::vector<double>& layer_inputs) {
    // The weighted sum is calculated at the Layer/Network level
    double sum = std::accumulate(layer_inputs.begin(), layer_inputs.end(), m_bias);
    m_output = m_activationFunction->activate(sum);
}

double Neuron::getOutput() const {
    return m_output;
}

void Neuron::addOutputSynapse(int target_idx, double weight) {
    m_output_synapses.push_back({target_idx, weight});
}

const std::vector<Synapse>& Neuron::getOutputSynapses() const {
    return m_output_synapses;
}

void Neuron::setBias(double bias) {
    m_bias = bias;
}

double Neuron::getBias() const {
    return m_bias;
}
