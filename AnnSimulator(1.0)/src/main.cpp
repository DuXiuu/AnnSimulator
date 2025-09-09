#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <sstream>
#include "Network.hpp"
#include "AnnImporter.hpp"
#include "AnnExporter.hpp"

void printHelp() {
    std::cout << "--- Artificial Neural Network Simulator ---" << std::endl;
    std::cout << "Usage: <command> [arguments...]" << std::endl << std::endl;
    std::cout << "FILE COMMANDS:" << std::endl;
    std::cout << "  load <filename>      - Load a network from .ann file" << std::endl;
    std::cout << "  save <filename>      - Save the current network to .ann file" << std::endl << std::endl;
    std::cout << "NETWORK INFO:" << std::endl;
    std::cout << "  info                 - Print general network statistics" << std::endl;
    std::cout << "  info layer           - List all layers and their neuron counts" << std::endl;
    std::cout << "  info layer <L>       - List all neurons in layer L with their biases" << std::endl;
    std::cout << "  info synapse <L> <N> - List synapses of neuron N in layer L" << std::endl << std::endl;
    std::cout << "NETWORK MODIFICATION:" << std::endl;
    std::cout << "  add layer <count>    - Add a new layer with <count> neurons" << std::endl;
    std::cout << "  remove layer <L>     - Remove layer L" << std::endl;
    std::cout << "  set bias <L> <N> <B> - Set bias of neuron N in layer L to B" << std::endl;
    std::cout << "  connect <L1> <N1> <L2> <N2> <W> - Connect neuron N1 in layer L1 to neuron N2 in layer L2" << std::endl << std::endl;
    std::cout << "INFERENCE:" << std::endl;
    std::cout << "  inference <in1> ...  - Run inference with the given inputs" << std::endl << std::endl;
    std::cout << "SYSTEM:" << std::endl;
    std::cout << "  help                 - Show this help message" << std::endl;
    std::cout << "  exit                 - Exit the program" << std::endl;
    std::cout << "----------------------------------------------------" << std::endl;
}

void handleInfo(Network& network, std::stringstream& ss) {
    std::string sub_cmd;
    ss >> sub_cmd;
    if (sub_cmd.empty()) {
        std::cout << "--- Network Information ---" << std::endl;
        std::cout << "Name: " << network.getName() << std::endl;
        std::cout << "Layer Count: " << network.getLayerCount() << std::endl;
        std::cout << "Total Neurons: " << network.getTotalNeuronCount() << std::endl;
    std::cout << "Total Synapses: " << network.getTotalSynapseCount() << std::endl;
        std::cout << "Is Valid for Inference: " << (network.isValid() ? "Yes" : "No") << std::endl;
        std::cout << "---------------------------" << std::endl;
    } else if (sub_cmd == "layer") {
        size_t layer_idx;
        if (!(ss >> layer_idx)) {
            for (size_t i = 0; i < network.getLayerCount(); ++i) {
                std::cout << "Layer " << i << ": " << network.getLayer(i)->getNeuronCount() << " neurons" << std::endl;
            }
        } else {
            const auto* layer = network.getLayer(layer_idx);
            for (size_t i = 0; i < layer->getNeuronCount(); ++i) {
                std::cout << "  Neuron " << i << ": Bias = " << layer->getNeuron(i)->getBias() << std::endl;
            }
        }
    } else if (sub_cmd == "synapse") {
        size_t l_idx, n_idx;
        ss >> l_idx >> n_idx;
        const auto* neuron = network.getLayer(l_idx)->getNeuron(n_idx);
        for (const auto& synapse : neuron->getOutputSynapses()) {
            std::cout << "  Connects to: Layer " << l_idx + 1 << ", Neuron " << synapse.target_neuron_idx << ", Weight = " << synapse.weight << std::endl;
        }
    }
}

int main() {
    std::unique_ptr<Network> network = std::make_unique<Network>();
    std::string command;

    printHelp();

    while (true) {
        std::cout << "> ";
        std::getline(std::cin, command);
        if (command.empty()) continue;

        std::stringstream ss(command);
        std::string cmd_token;
        ss >> cmd_token;

        try {
            if (cmd_token == "exit") {
                break;
            } else if (cmd_token == "help") {
                printHelp();
            } else if (cmd_token == "load") {
                std::string filename; ss >> filename;
                network = AnnImporter::loadFromFile(filename);
            } else if (cmd_token == "save") {
                std::string filename; ss >> filename;
                if(network) AnnExporter::saveToFile(*network, filename);
            } else if (cmd_token == "info") {
                if(network) handleInfo(*network, ss);
            } else if (cmd_token == "add") {
                std::string sub_cmd; ss >> sub_cmd;
                if (sub_cmd == "layer") {
                    size_t count; ss >> count;
                    network->addLayer(count);
                    std::cout << "Added a new layer with " << count << " neurons." << std::endl;
                }
            } else if (cmd_token == "remove") {
                std::string sub_cmd; ss >> sub_cmd;
                if (sub_cmd == "layer") {
                    size_t idx; ss >> idx;
                    network->removeLayer(idx);
                    std::cout << "Removed layer " << idx << "." << std::endl;
                }
            } else if (cmd_token == "set") {
                std::string sub_cmd; ss >> sub_cmd;
                if (sub_cmd == "bias") {
                    size_t l_idx, n_idx; double bias; ss >> l_idx >> n_idx >> bias;
                    network->getLayer(l_idx)->getNeuron(n_idx)->setBias(bias);
                    std::cout << "Set bias for L" << l_idx << " N" << n_idx << " to " << bias << "." << std::endl;
                }
            } else if (cmd_token == "connect") {
                size_t l1, n1, l2, n2; double w; ss >> l1 >> n1 >> l2 >> n2 >> w;
                network->connect(l1, n1, l2, n2, w);
                 std::cout << "Connected L" << l1 << " N" << n1 << " to L" << l2 << " N" << n2 << " with weight " << w << "." << std::endl;
            } else if (cmd_token == "inference") {
                std::vector<double> inputs;
                double val;
                while (ss >> val) inputs.push_back(val);
                if(network) {
                    std::vector<double> outputs = network->inference(inputs);
                    std::cout << "Inference result: ";
                    for (size_t i = 0; i < outputs.size(); ++i) {
                        std::cout << outputs[i] << (i == outputs.size() - 1 ? "" : ", ");
                    }
                    std::cout << std::endl;
                }
            } else {
                std::cout << "Unknown command: " << cmd_token << std::endl;
            }
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << std::endl;
        }
    }

    return 0;
}