#ifndef ANN_EXPORTER_HPP
#define ANN_EXPORTER_HPP

#include <string>
#include "Network.hpp"

class AnnExporter {
public:
    // Saves the network structure to a .ann file
    static bool saveToFile(const Network& network, const std::string& filename);
};

#endif // ANN_EXPORTER_HPP