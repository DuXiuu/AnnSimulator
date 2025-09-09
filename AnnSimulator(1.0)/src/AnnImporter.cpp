#include "AnnImporter.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <map>

// Temporary struct for neuron definition during parsing
struct TempNeuronDef {
    double bias;
    int activation_type;
    int original_idx;
};

// Temporary struct for layer definition
struct TempLayerDef {
    int start_neuron_idx;
    int end_neuron_idx;
};

// Temporary struct for synapse definition
struct TempSynapseDef {
    int from_neuron_idx;
    int to_neuron_idx;
    double weight;
};

std::unique_ptr<Network> AnnImporter::loadFromFile(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        return nullptr;
    }

    auto network = std::make_unique<Network>();
    std::string net_name;
    std::vector<TempNeuronDef> neuron_defs;
    std::vector<TempLayerDef> layer_defs;
    std::vector<TempSynapseDef> synapse_defs;
    int neuron_counter = 0;

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;

        std::stringstream ss(line);
        char type;
        ss >> type;

        if (type == 'G') {
            ss >> net_name;
        } else if (type == 'N') {
            double bias; int act_type;
            ss >> bias >> act_type;
            neuron_defs.push_back({bias, act_type, neuron_counter++});
        } else if (type == 'L') {
            int start, end;
            ss >> start >> end;
            layer_defs.push_back({start, end});
        } else if (type == 'S') {
            int from, to; double weight;
            ss >> from >> to >> weight;
            synapse_defs.push_back({from, to, weight});
        }
    }

    if (neuron_defs.empty() || layer_defs.empty()) {
        std::cerr << "Error: ANN file is missing neuron or layer definitions." << std::endl;
        return nullptr;
    }

    network->setName(net_name);

    // 1. Create layers and neurons
    std::map<int, int> neuron_orig_idx_to_layer_idx;
    std::map<int, int> neuron_orig_idx_to_in_layer_idx;

    for (size_t i = 0; i < layer_defs.size(); ++i) {
        const auto& l_def = layer_defs[i];
        int neuron_count_in_layer = l_def.end_neuron_idx - l_def.start_neuron_idx + 1;
        const auto& first_neuron_def = neuron_defs[l_def.start_neuron_idx];
        auto layer = std::make_unique<Layer>(neuron_count_in_layer, 0, 0); // Create with default values first
        
        for (int j = 0; j < neuron_count_in_layer; ++j) {
            int original_neuron_idx = l_def.start_neuron_idx + j;
            const auto& n_def = neuron_defs[original_neuron_idx];
            Neuron* neuron = layer->getNeuron(j);
            neuron->setBias(n_def.bias);

            neuron_orig_idx_to_layer_idx[original_neuron_idx] = i;
            neuron_orig_idx_to_in_layer_idx[original_neuron_idx] = j;
        }
        network->addLayer(std::move(layer));
    }

    // 2. Create synapse connections
    for (const auto& s_def : synapse_defs) {
        if (s_def.from_neuron_idx == -1) { 
            continue;
        }

        int from_layer_idx = neuron_orig_idx_to_layer_idx[s_def.from_neuron_idx];
        int to_layer_idx = neuron_orig_idx_to_layer_idx[s_def.to_neuron_idx];

        if (from_layer_idx >= to_layer_idx) {
             // This can be a check for feed-forward network
        }

        Layer* from_layer = network->getLayer(from_layer_idx);
        Neuron* from_neuron = from_layer->getNeuron(neuron_orig_idx_to_in_layer_idx[s_def.from_neuron_idx]);
        int target_neuron_in_layer_idx = neuron_orig_idx_to_in_layer_idx[s_def.to_neuron_idx];

        from_neuron->addOutputSynapse(target_neuron_in_layer_idx, s_def.weight);
    }

    std::cout << "Network '" << net_name << "' loaded successfully." << std::endl;
    return network;
}