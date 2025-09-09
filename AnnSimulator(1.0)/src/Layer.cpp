#include "Layer.hpp"
#include <stdexcept>

Layer::Layer(int neuron_count, double initial_bias, int activation_type) {
    for (int i = 0; i < neuron_count; ++i) {
        m_neurons.push_back(std::make_unique<Neuron>(initial_bias, activation_type));
    }
}

void Layer::feedForward(const Layer& prev_layer) {
    for (size_t i = 0; i < m_neurons.size(); ++i) {
        std::vector<double> inputs_to_this_neuron;
        for (size_t j = 0; j < prev_layer.getNeuronCount(); ++j) {
            const auto* prev_neuron = prev_layer.getNeuron(j);
            for (const auto& synapse : prev_neuron->getOutputSynapses()) {
                if (synapse.target_neuron_idx == static_cast<int>(i)) {
                    inputs_to_this_neuron.push_back(prev_neuron->getOutput() * synapse.weight);
                }
            }
        }
        m_neurons[i]->feedForward(inputs_to_this_neuron);
    }
}

void Layer::setInput(const std::vector<double>& inputs) {
    if (inputs.size() != m_neurons.size()) {
        throw std::invalid_argument("Input size mismatch for the input layer.");
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        // For the input layer, we directly use the input as the neuron's "output".
        // This is a simplification. In our design, all neurons are treated the same,
        // so we use a simple feedForward to set the value.
        m_neurons[i]->feedForward({inputs[i]}); 
    }
}

std::vector<double> Layer::getOutputs() const {
    std::vector<double> outputs;
    outputs.reserve(m_neurons.size());
    for (const auto& neuron : m_neurons) {
        outputs.push_back(neuron->getOutput());
    }
    return outputs;
}

Neuron* Layer::getNeuron(int index) {
    return m_neurons.at(index).get();
}

const Neuron* Layer::getNeuron(int index) const {
    return m_neurons.at(index).get();
}

size_t Layer::getNeuronCount() const {
    return m_neurons.size();
}
