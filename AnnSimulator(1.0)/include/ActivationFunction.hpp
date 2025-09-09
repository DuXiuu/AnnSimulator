#ifndef ACTIVATION_FUNCTION_HPP
#define ACTIVATION_FUNCTION_HPP

#include <cmath>
#include <algorithm> // For std::max

// Base class for activation functions
class ActivationFunction {
public:
    virtual ~ActivationFunction() = default;
    virtual double activate(double x) const = 0;
};

// Sigmoid function
class Sigmoid : public ActivationFunction {
public:
    double activate(double x) const override {
        return 1.0 / (1.0 + std::exp(-x));
    }
};

// Tanh function
class Tanh : public ActivationFunction {
public:
    double activate(double x) const override {
        return std::tanh(x);
    }
};

// ReLU function
class ReLU : public ActivationFunction {
public:
    double activate(double x) const override {
        return std::max(0.0, x);
    }
};

// Linear function (i.e., no activation)
class Linear : public ActivationFunction {
public:
    double activate(double x) const override {
        return x;
    }
};

#endif // ACTIVATION_FUNCTION_HPP