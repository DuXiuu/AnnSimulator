#ifndef ANN_IMPORTER_HPP
#define ANN_IMPORTER_HPP

#include <string>
#include <memory>
#include "Network.hpp"

class AnnImporter {
public:
    // Loads and builds a network from a .ann file
    static std::unique_ptr<Network> loadFromFile(const std::string& filename);
};

#endif // ANN_IMPORTER_HPP