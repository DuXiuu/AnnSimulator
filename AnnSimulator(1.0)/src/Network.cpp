#include "Network.hpp"
#include <iostream>
#include <stdexcept>
#include <numeric>

Network::Network() : m_name("Untitled Network") {}

void Network::addLayer(std::unique_ptr<Layer> layer) {
    m_layers.push_back(std::move(layer));
}

std::vector<double> Network::inference(const std::vector<double>& inputs) {
    if (m_layers.empty() || !isValid()) {
        throw std::runtime_error("Network is invalid or empty, cannot run inference.");
    }
    m_layers.front()->setInput(inputs);
    for (size_t i = 1; i < m_layers.size(); ++i) {
        m_layers[i]->feedForward(*m_layers[i-1]);
    }
    return m_layers.back()->getOutputs();
}

void Network::setName(const std::string& name) {
    m_name = name;
}

const std::string& Network::getName() const {
    return m_name;
}

size_t Network::getLayerCount() const {
    return m_layers.size();
}

Layer* Network::getLayer(size_t index) {
    return m_layers.at(index).get();
}

const Layer* Network::getLayer(size_t index) const {
    return m_layers.at(index).get();
}

size_t Network::getTotalNeuronCount() const {
    size_t count = 0;
    for (const auto& layer : m_layers) {
        count += layer->getNeuronCount();
    }
    return count;
}

size_t Network::getTotalSynapseCount() const {
    size_t count = 0;
    for (const auto& layer : m_layers) {
        for (size_t i = 0; i < layer->getNeuronCount(); ++i) {
            count += layer->getNeuron(i)->getOutputSynapses().size();
        }
    }
    return count;
}

int Network::findGlobalNeuronIndex(size_t layer_idx, size_t neuron_idx_in_layer) const {
    if (layer_idx >= m_layers.size()) return -1;
    int global_index = 0;
    for (size_t i = 0; i < layer_idx; ++i) {
        global_index += m_layers[i]->getNeuronCount();
    }
    return global_index + neuron_idx_in_layer;
}

void Network::addLayer(size_t neuron_count) {
    // Default bias to 0, default activation to linear
    m_layers.push_back(std::make_unique<Layer>(neuron_count, 0.0, 0));
}

void Network::removeLayer(size_t layer_idx) {
    if (layer_idx >= m_layers.size()) {
        throw std::out_of_range("Layer index out of range.");
    }
    // Warning: This invalidates synapses pointing to the removed layer.
    m_layers.erase(m_layers.begin() + layer_idx);
}

void Network::connect(size_t from_layer, size_t from_neuron, size_t to_layer, size_t to_neuron, double weight) {
    if (from_layer >= m_layers.size() || to_layer >= m_layers.size()) {
        throw std::out_of_range("Layer index out of range.");
    }
    if (from_layer + 1 != to_layer) {
        // For simplicity, we only allow connections to the next adjacent layer.
        throw std::invalid_argument("Connection is only allowed to the next adjacent layer.");
    }
    getLayer(from_layer)->getNeuron(from_neuron)->addOutputSynapse(to_neuron, weight);
}

bool Network::isValid() const {
    if (m_layers.empty()) return false;
    for(size_t i = 0; i < m_layers.size(); ++i) {
        const auto& layer = m_layers[i];
        if (layer->getNeuronCount() == 0) return false;
        // More complex checks can be added here, e.g., for dangling synapses.
    }
    return true;
}