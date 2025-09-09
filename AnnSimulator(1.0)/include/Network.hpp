#ifndef NETWORK_HPP
#define NETWORK_HPP

#include <string>
#include <vector>
#include <memory>
#include "Layer.hpp"

class Network {
public:
    Network();

    // Core Functions
    void addLayer(std::unique_ptr<Layer> layer);
    std::vector<double> inference(const std::vector<double>& inputs);

    // Getters & Setters
    void setName(const std::string& name);
    const std::string& getName() const;
    size_t getLayerCount() const;
    Layer* getLayer(size_t index);
    const Layer* getLayer(size_t index) const;
    size_t getTotalNeuronCount() const;
    size_t getTotalSynapseCount() const;
    int findGlobalNeuronIndex(size_t layer_idx, size_t neuron_idx_in_layer) const;

    // Model Modification
    void addLayer(size_t neuron_count);
    void removeLayer(size_t layer_idx);
    void connect(size_t from_layer, size_t from_neuron, size_t to_layer, size_t to_neuron, double weight);

    // Validation
    bool isValid() const;

private:
    std::string m_name;
    std::vector<std::unique_ptr<Layer>> m_layers;
};

#endif // NETWORK_HPP
